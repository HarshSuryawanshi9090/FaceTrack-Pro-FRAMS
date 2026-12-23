from flask import Flask, render_template, request, session, send_file
import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
from datetime import date
import sqlite3
import re
import hmac
import json
import csv
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(BASE_DIR, 'Training images')
DB_PATH = os.path.join(BASE_DIR, 'information.db')
CSV_PATH = os.path.join(BASE_DIR, 'attendance.csv')


def init_db():
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute('''CREATE TABLE IF NOT EXISTS Attendance
                        (NAME TEXT NOT NULL,
                         Time TEXT NOT NULL,
                         Date TEXT NOT NULL)''')
        conn.commit()
    finally:
        conn.close()


def sanitize_filename(raw_name):
    cleaned = os.path.basename(raw_name.strip())
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', cleaned).strip('. ')
    return cleaned


name="amlan"
app = Flask(__name__)
app.secret_key = os.environ.get('FRAMS_SECRET_KEY') or os.urandom(32)
init_db()

@app.route('/new', methods=['GET', 'POST'])
def new():
    if request.method=="POST":
        return render_template('index.html')
    else:
        return "Everything is okay!"

@app.route('/name', methods=['GET', 'POST'])
def name():
    if request.method=="POST":
        name1=request.form['name1']
        name2=request.form['name2']

        safe_name = sanitize_filename(name1)
        if not safe_name:
            return 'Invalid student name', 400
        os.makedirs(TRAINING_DIR, exist_ok=True)

        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            cam.release()
            return 'Unable to open webcam. Please check camera permissions and connection.', 500

       # cv2.namedWindow("Face Recogniser")

    

        while True:
            ret, frame = cam.read()
            if not ret:
                print("failed to grab frame")
                break
            cv2.imshow("Press Space to capture image", frame)

            k = cv2.waitKey(1)
            if k%256 == 27:
                # ESC pressed
                print("Escape hit, closing...")
                break
            elif k%256 == 32:
                # SPACE pressed
                img_name = safe_name + ".png"
                cv2.imwrite(os.path.join(TRAINING_DIR, img_name), frame)
                print("{} written!".format(img_name))

                

        cam.release()

        cv2.destroyAllWindows()
        return render_template('image.html')
    else:
        return 'All is not well'

@app.route("/",methods=["GET","POST"])
def recognize():
     if request.method=="POST":
        os.makedirs(TRAINING_DIR, exist_ok=True)
        images = []
        classNames = []
        myList = os.listdir(TRAINING_DIR)
        print(myList)
        for cl in myList:
            curImg = cv2.imread(os.path.join(TRAINING_DIR, cl))
            if curImg is None:
                print(f"Skipping unreadable file: {cl}")
                continue
            images.append(curImg)
            classNames.append(os.path.splitext(cl)[0])
        print(classNames)
        
        def findEncodings(images, names):
            encodeList = []
            validNames = []
            for img, label in zip(images, names):
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                encs = face_recognition.face_encodings(img)
                if not encs:
                    print(f"Can't encode face in: {label}")
                    continue
                encodeList.append(encs[0])
                validNames.append(label)
            return encodeList, validNames

        def markData(name):
            print("The Attended Person is ", name)
            now = datetime.now()
            dtString = now.strftime('%H:%M')
            today = date.today().isoformat()
            print("Today's date:", today)
            conn = sqlite3.connect(DB_PATH)
            try:
                conn.execute('''CREATE TABLE IF NOT EXISTS Attendance
                                (NAME TEXT  NOT NULL,
                                 Time  TEXT NOT NULL ,Date TEXT NOT NULL)''')
                existing = conn.execute(
                    "SELECT 1 FROM Attendance WHERE NAME=? AND Date=? LIMIT 1",
                    (name, today),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        "INSERT INTO Attendance (NAME,Time,Date) values (?,?,?)",
                        (name, dtString, today),
                    )
                    conn.commit()
                    print("Name Updated :", name)
                    print("Time Updated :", dtString)
            finally:
                conn.close()
            

        
        def markAttendance(name):
            if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
                with open(CSV_PATH, 'w', encoding='utf-8', newline='') as f:
                    f.write('Name,Time\n')
            with open(CSV_PATH, 'r+', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                nameList = []
                for line in content.splitlines():
                    if not line.strip():
                        continue
                    entry = line.split(',')
                    nameList.append(entry[0].strip())
                if name not in nameList:
                    now = datetime.now()
                    dtString = now.strftime('%H:%M')
                    prefix = '' if (not content or content.endswith('\n')) else '\n'
                    f.write(f'{prefix}{name},{dtString}\n')
    


        
        # ### FOR CAPTURING SCREEN RATHER THAN WEBCAM
        # def captureScreen(bbox=(300,300,690+300,530+300)):
        #     capScr = np.array(ImageGrab.grab(bbox))
        #     capScr = cv2.cvtColor(capScr, cv2.COLOR_RGB2BGR)
        #     return capScr
        
        encodeListKnown, classNames = findEncodings(images, classNames)
        if not encodeListKnown:
            return 'No valid training faces found in Training images.', 400
        print('Encoding Complete')
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            return 'Unable to open webcam. Please check camera permissions and connection.', 500
        
        while True:
            success, img = cap.read()
            if not success or img is None:
                print("Failed to grab frame")
                break
            #img = captureScreen()
            imgS = cv2.resize(img,(0,0),None,0.25,0.25)
            imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)
        
            facesCurFrame = face_recognition.face_locations(imgS)
            encodesCurFrame = face_recognition.face_encodings(imgS,facesCurFrame)
        
            for encodeFace,faceLoc in zip(encodesCurFrame,facesCurFrame):
                matches = face_recognition.compare_faces(encodeListKnown,encodeFace)
                faceDis = face_recognition.face_distance(encodeListKnown,encodeFace)
                #print(faceDis)
                matchIndex = np.argmin(faceDis)
        
                if faceDis[matchIndex]< 0.50:
                    name = classNames[matchIndex].upper()
                    markAttendance(name)
                    markData(name)
                else:
                    name = 'Unknown'
                #print(name)
                y1,x2,y2,x1 = faceLoc
                y1, x2, y2, x1 = y1*4,x2*4,y2*4,x1*4
                cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.rectangle(img,(x1,y2-35),(x2,y2),(0,255,0),cv2.FILLED)
                cv2.putText(img,name,(x1+6,y2-6),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),2)
            cv2.imshow('Punch your Attendance',img)
            c=cv2.waitKey(1)
            if c == 27:
                break
        cap.release()
        cv2.destroyAllWindows()

        return render_template('first.html')
        
     else:
        return render_template('main.html')


@app.route('/login', methods=['POST'])
def login():
    json_data = request.get_json(silent=True)
    if json_data is None:
        try:
            json_data = json.loads(request.data.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            return 'failed', 400
    username = str(json_data.get('username', ''))
    password = str(json_data.get('password', ''))
    if not username or not password:
        return 'failed'

    admin_user = os.environ.get('FRAMS_ADMIN_USER')
    admin_pass = os.environ.get('FRAMS_ADMIN_PASS')
    if admin_user and admin_pass:
        if hmac.compare_digest(username, admin_user) and hmac.compare_digest(password, admin_pass):
            session['username'] = username
            return 'success'
        return 'failed'

    cred_path = os.path.join(BASE_DIR, 'cred.csv')
    if os.path.isfile(cred_path):
        with open(cred_path, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get('username') == username and hmac.compare_digest(row.get('password', ''), password):
                    session['username'] = username
                    return 'success'
    return 'failed'


@app.route('/checklogin')
def checklogin():
    if 'username' in session:
        return session['username']
    return 'False'


@app.route('/how',methods=["GET","POST"])
def how():
    return render_template('form.html')
@app.route('/data',methods=["GET","POST"])
def data():
    if request.method=="POST":
        admin_user = os.environ.get('FRAMS_ADMIN_USER')
        admin_pass = os.environ.get('FRAMS_ADMIN_PASS')
        if admin_user and admin_pass:
            submitted_user = request.form.get('username', '')
            submitted_pass = request.form.get('pass', '')
            if not (hmac.compare_digest(submitted_user, admin_user) and hmac.compare_digest(submitted_pass, admin_pass)):
                return render_template('form1.html')

        today = date.today().isoformat()
        print(today)
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            print("Opened database successfully")
            cur.execute("SELECT DISTINCT NAME,Time, Date from Attendance where Date=?", (today,))
            rows = cur.fetchall()
            print(rows)
            print("Operation done successfully")
        finally:
            conn.close()

        return render_template('form2.html', rows=rows)
    else:
        return render_template('form1.html')


            
@app.route('/whole',methods=["GET","POST"])
def whole():
    today = date.today().isoformat()
    print(today)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.row_factory = sqlite3.Row 
        cur = conn.cursor() 
        print("Opened database successfully")
        cur.execute("SELECT DISTINCT NAME,Time, Date from Attendance")
        rows = cur.fetchall()
    finally:
        conn.close()
    return render_template('form3.html', rows=rows)

@app.route('/dashboard', methods=["GET", "POST"])
def dashboard():
    today = date.today().isoformat()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT DISTINCT NAME, Time, Date FROM Attendance")
        rows = cur.fetchall()
    finally:
        conn.close()

    # Deduplicate per (NAME, Date) for accurate attendance counts
    seen_name_date = set()
    by_person = Counter()
    by_date = Counter()
    present_today = set()
    for row in rows:
        name_val = (row['NAME'] or '').strip().upper()
        date_val = (row['Date'] or '').strip()
        if not name_val:
            continue
        key = (name_val, date_val)
        if key not in seen_name_date:
            seen_name_date.add(key)
            by_person[name_val] += 1
            if date_val:
                by_date[date_val] += 1
        if date_val == today:
            present_today.add(name_val)

    person_stats = by_person.most_common()
    max_person = max((c for _, c in person_stats), default=1)
    # Show up to 14 most recent ISO-sorted dates
    iso_dates = sorted([d for d in by_date if re.match(r'^\d{4}-\d{2}-\d{2}$', d)])[-14:]
    date_stats = [(d, by_date[d]) for d in iso_dates]
    max_date = max((c for _, c in date_stats), default=1)

    os.makedirs(TRAINING_DIR, exist_ok=True)
    registered_count = len([
        f for f in os.listdir(TRAINING_DIR)
        if os.path.isfile(os.path.join(TRAINING_DIR, f))
        and os.path.splitext(f)[1].lower() in ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
    ])

    recent_rows = sorted(
        rows,
        key=lambda r: (r['Date'] or '', r['Time'] or ''),
        reverse=True,
    )[:15]

    powerbi_url = os.environ.get('FRAMS_POWERBI_URL', '').strip()
    return render_template(
        'dashboard.html',
        today=today,
        total_records=len(seen_name_date),
        present_today_count=len(present_today),
        present_today_names=sorted(present_today),
        registered_count=registered_count,
        unique_attendees=len(by_person),
        person_stats=person_stats,
        max_person=max_person,
        date_stats=date_stats,
        max_date=max_date,
        recent_rows=recent_rows,
        powerbi_url=powerbi_url,
    )


@app.route('/download-csv', methods=["GET"])
def download_csv():
    if not os.path.isfile(CSV_PATH):
        with open(CSV_PATH, 'w', encoding='utf-8', newline='') as f:
            f.write('Name,Time\n')
    return send_file(CSV_PATH, as_attachment=True, download_name='attendance.csv', mimetype='text/csv')


# Sending Email about the attendance report to faculties/parents
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from email.mime.text import MIMEText


def sendMail(user=None, pwd=None, rcv=None, smtp_host="smtp.gmail.com", smtp_port=587):
    user = user or os.environ.get('FRAMS_SMTP_USER', '')
    pwd = pwd or os.environ.get('FRAMS_SMTP_PASS', '')
    rcv = rcv or os.environ.get('FRAMS_REPORT_TO', '')
    if not (user and pwd and rcv):
        raise ValueError("Missing SMTP configuration. Set FRAMS_SMTP_USER, FRAMS_SMTP_PASS, and FRAMS_REPORT_TO.")
    if not os.path.isfile(CSV_PATH):
        raise FileNotFoundError(f"Attendance report not found: {CSV_PATH}")

    mssg = MIMEMultipart()
    mssg["Subject"] = "FRAMS Attendance Report CSV"
    mssg["From"] = user
    mssg["To"] = rcv

    body = '''
        <html>
        <body>
         <h1>FRAMS Attendance Report</h1>
         <h2>Contains the latest attendance records exported from FRAMS.</h2>
         <p>Do not share confidential information with anyone.</p>
        </body>
        </html>
         '''
    mssg.attach(MIMEText(body, 'html'))

    with open(CSV_PATH, 'rb') as f:
        mssg.attach(MIMEApplication(f.read(), Name="attendance.csv"))

    server = smtplib.SMTP(smtp_host, int(smtp_port))
    try:
        server.starttls()
        server.login(user, pwd)
        server.sendmail(user, rcv, mssg.as_string())
    finally:
        server.quit()


@app.route('/send-report', methods=["POST"])
def send_report():
    try:
        sendMail()
        return 'Attendance report email sent successfully.', 200
    except ValueError as exc:
        return str(exc), 400
    except Exception as exc:
        return f'Failed to send email report: {exc}', 500




if __name__ == '__main__':
    app.run(debug=True)



