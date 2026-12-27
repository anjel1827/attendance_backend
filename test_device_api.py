import os
import importlib.util
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient


class DeviceApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        os.environ['LIVETRACE_DB'] = str(Path(cls.temp.name) / 'test.db')
        os.environ['LIVETRACE_ADMIN_PASSWORD'] = 'test-admin-password'
        os.environ['LIVETRACE_ADMIN_EMAIL'] = 'admin'
        os.environ['LIVETRACE_PUBLIC_ORIGIN'] = ''
        os.environ['LIVETRACE_SCHOOL_TIMEZONE'] = 'Africa/Cairo'
        os.environ['LIVETRACE_LEGACY_TIMEZONE'] = 'UTC'
        import api
        cls.api = api
        cls.client = TestClient(api.app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.temp.cleanup()

    def setUp(self):
        api = self.api
        self.token = 'a' * 43
        self.headers = {'Authorization': 'Bearer ' + self.token}
        self.detected = datetime.now(timezone.utc) - timedelta(seconds=5)
        opened = (self.detected - timedelta(minutes=5)).isoformat()
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = 1
        with api.database() as db:
            db.execute("UPDATE settings SET lesson_grace_minutes=10 WHERE id=1")
            for table in ('device_attendance_events', 'lesson_roster', 'lessons', 'camera_devices', 'attendance', 'vectors', 'photos', 'students', 'password_resets', 'invitations'):
                db.execute(f'DELETE FROM {table}')
            db.execute("DELETE FROM accounts WHERE username!='admin'")
            db.executemany('INSERT INTO students VALUES(?,?,?,?,?,1)', [
                ('s1', 'First', 'A', None, '2025-01-01'),
                ('s2', 'Other class', 'B', None, '2025-01-01'),
                ('s3', 'No roster', 'A', None, '2025-01-01'),
            ])
            db.executemany('INSERT INTO vectors VALUES(?,?)', [(s, vector.tobytes()) for s in ('s1','s2','s3')])
            db.execute('INSERT INTO camera_devices(name,grade,secret_hash) VALUES(?,?,?)', ('Pi','A',api.token_hash(self.token)))
            db.execute('INSERT INTO lessons(id,title,grade,teacher,opened) VALUES(1,?,?,?,?)', ('Math','A','teacher',opened))
            db.execute('INSERT INTO lesson_roster(lesson,student) VALUES(1,?)', ('s1',))

    def get_snapshot(self):
        response = self.client.get('/api/device/embeddings', headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def event(self, **overrides):
        return {'event_id':'event-1', 'lesson_id':1, 'student_id':'s1', 'detected_at':self.detected.isoformat(), **overrides}

    def post_event(self, **overrides):
        return self.client.post('/api/device/attendance', headers=self.headers, json=self.event(**overrides))

    def test_snapshot_scope_and_version(self):
        login = self.client.post('/api/login', json={'username': 'admin', 'password': 'test-admin-password'})
        self.assertEqual(login.status_code, 200, login.text)
        self.assertEqual(self.client.get('/api/camera-devices').json()[0]['sync_status'], 'not_synced')
        snapshot = self.get_snapshot()
        self.assertEqual(snapshot['model'], 'buffalo_sc')
        self.assertEqual(snapshot['dimensions'], 512)
        self.assertEqual([s['student_id'] for s in snapshot['students']], ['s1','s3'])
        self.assertEqual(len(snapshot['students'][0]['embeddings'][0]), 512)
        unchanged = self.client.get('/api/device/embeddings', headers=self.headers, params={'version': snapshot['version']})
        self.assertEqual(unchanged.json(), {'version': snapshot['version'], 'changed': False})
        ack = self.client.post('/api/device/sync/ack', headers=self.headers, json={'version':snapshot['version']})
        self.assertEqual(ack.status_code, 200, ack.text)
        self.assertEqual(self.client.get('/api/camera-devices').json()[0]['sync_status'], 'synced')
        with self.api.database() as db:
            self.assertEqual(db.execute('SELECT synced_version FROM camera_devices').fetchone()[0], snapshot['version'])
            db.execute('UPDATE students SET name=? WHERE id=?', ('Renamed','s1'))
        self.assertNotEqual(self.get_snapshot()['version'], snapshot['version'])
        self.assertEqual(self.client.get('/api/camera-devices').json()[0]['sync_status'], 'pending')
        self.assertEqual(self.client.post('/api/device/sync/ack', headers=self.headers, json={'version':snapshot['version']}).status_code, 409)
        renamed = self.get_snapshot()
        with self.api.database() as db:
            vector = np.zeros(512, dtype=np.float32)
            vector[1] = 1
            db.execute('UPDATE vectors SET data=? WHERE student=?', (vector.tobytes(), 's1'))
        refreshed = self.get_snapshot()
        self.assertNotEqual(refreshed['version'], renamed['version'])
        self.assertEqual(refreshed['students'][0]['embeddings'][0][1], 1)
        with self.api.database() as db:
            db.execute('UPDATE students SET active=0 WHERE id=?', ('s1',))
        self.assertEqual([s['student_id'] for s in self.get_snapshot()['students']], ['s3'])

    def test_attendance_and_idempotency(self):
        first = self.post_event()
        self.assertEqual(first.status_code, 200, first.text)
        self.assertFalse(first.json()['duplicate'])
        self.assertTrue(self.post_event().json()['duplicate'])
        self.assertEqual(self.post_event(student_id='s3').status_code, 409)
        with self.api.database() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM device_attendance_events').fetchone()[0], 1)
            self.assertEqual(db.execute('SELECT arrived FROM lesson_roster').fetchone()[0], self.api.utc_iso(self.detected))

    def test_scope_and_device_auth(self):
        self.assertEqual(self.client.get('/api/device/embeddings').status_code, 401)
        self.assertEqual(self.client.post('/api/device/attendance', json=self.event()).status_code, 401)
        self.assertEqual(self.post_event(student_id='s2').status_code, 404)
        self.assertEqual(self.post_event(student_id='s3').status_code, 404)
        self.assertEqual(self.post_event(lesson_id=999).status_code, 409)
        with self.api.database() as db:
            db.execute('UPDATE camera_devices SET revoked=1')
        self.assertEqual(self.client.get('/api/device/embeddings', headers=self.headers).status_code, 401)

    def test_offline_event_for_closed_lesson(self):
        closed = (self.detected + timedelta(seconds=1)).isoformat()
        with self.api.database() as db:
            db.execute('UPDATE lessons SET closed=? WHERE id=1', (closed,))
        self.assertEqual(self.post_event().status_code, 200)
        self.assertEqual(self.post_event(event_id='event-2', detected_at=(self.detected+timedelta(seconds=2)).isoformat()).status_code, 409)

    def test_presentation_records_cannot_be_viewed_or_checked_in(self):
        self.assertEqual(self.client.post('/api/login', json={'username':'admin','password':'test-admin-password'}).status_code, 200)
        opened = (self.detected - timedelta(minutes=15)).isoformat()
        closed = self.detected.isoformat()
        day = self.api.school_day((self.detected - timedelta(minutes=5)).isoformat())
        with self.api.database() as db:
            db.execute('INSERT INTO lessons(id,title,grade,teacher,opened,closed,is_demo) VALUES(2,?,?,?,?,?,1)', ('Old presentation','A','teacher',opened,closed))
            db.execute('INSERT INTO lesson_roster(lesson,student,arrived) VALUES(2,?,?)', ('s1',closed))
            db.execute('INSERT INTO lessons(id,title,grade,teacher,opened,is_demo) VALUES(3,?,?,?,?,1)', ('Open presentation','B','teacher',opened))
            db.execute('INSERT INTO lesson_roster(lesson,student) VALUES(3,?)', ('s2',))
            db.execute('INSERT INTO camera_devices(name,grade,secret_hash) VALUES(?,?,?)', ('Pi B','B',self.api.token_hash('b'*43)))
        lessons = self.client.get('/api/lessons', params={'day':day,'demo':'true'}).json()['lessons']
        self.assertEqual([lesson['id'] for lesson in lessons], [1])
        calendar = self.client.get('/api/attendance-calendar', params={'month':day,'demo':'true'}).json()
        self.assertEqual(sum(row['lessons'] for row in calendar), 1)
        self.assertEqual(self.client.get('/api/lesson-totals?demo=true').json(), [])
        self.assertNotIn('demo_day', self.client.get('/api/dashboard').json())
        self.assertEqual(self.client.post('/api/lessons/2/close').status_code, 404)
        headers = {'Authorization':'Bearer '+'b'*43}
        self.assertIsNone(self.client.get('/api/device/lesson', headers=headers).json()['lesson'])
        self.assertEqual(self.client.post('/api/device/lessons/3/check-in', headers=headers, json={'image':'invalid'}).status_code, 409)
        with self.api.database() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM lessons WHERE is_demo=1').fetchone()[0], 2)

    def test_daily_register_includes_live_lesson_arrivals_without_duplicates(self):
        client = self.client
        self.assertEqual(client.post('/api/login', json={'username':'admin','password':'test-admin-password'}).status_code, 200)
        self.assertEqual(self.post_event().status_code, 200)
        detected = self.detected
        day = self.api.school_day(detected)
        later = (detected + timedelta(minutes=1)).isoformat()
        with self.api.database() as db:
            db.execute('INSERT INTO lessons(id,title,grade,teacher,opened,closed,is_demo) VALUES(2,?,?,?,?,?,0)', ('Second lesson','A','teacher',later,later))
            db.execute('INSERT INTO lesson_roster(lesson,student,arrived) VALUES(2,?,?)', ('s1',later))
            db.execute('INSERT INTO lessons(id,title,grade,teacher,opened,closed,is_demo) VALUES(3,?,?,?,?,?,1)', ('Old presentation','A','teacher',later,later))
            db.execute('INSERT INTO lesson_roster(lesson,student,arrived) VALUES(3,?,?)', ('s3',later))
        dashboard = client.get('/api/dashboard',params={'day':day}).json()
        rows = {row['id']:row for row in dashboard['rows']}
        self.assertEqual(rows['s1']['status'], 'Present')
        self.assertEqual(rows['s1']['arrival'], self.api.utc_iso(detected))
        self.assertIsNone(rows['s3']['arrival'])
        self.assertEqual(dashboard['history'], [{'day':day,'status':'Present','count':1}])
        self.assertEqual(len(dashboard['activity']), 1)
        with self.api.database() as db:
            db.execute('INSERT INTO attendance VALUES(?,?,?,?)', ('s1',day,'08:30:00','Late'))
        dashboard = client.get('/api/dashboard',params={'day':day}).json()
        row = next(row for row in dashboard['rows'] if row['id']=='s1')
        self.assertEqual((row['arrival'],row['status']), (self.api.utc_iso(detected),'Present'))
        self.assertEqual(dashboard['history'], [{'day':day,'status':'Present','count':1}])
        self.assertEqual(len(dashboard['activity']),1)
        # A daily-only manual check-in has no session opening time and must not be late.
        with patch.object(self.api,'utc_now',return_value=detected):
            self.assertIn('Present',client.post('/api/manual/s3').json()['message'])
        dashboard=client.get('/api/dashboard',params={'day':day}).json()
        self.assertEqual(next(row for row in dashboard['rows'] if row['id']=='s3')['status'],'Present')
        self.assertNotIn('cutoff',dashboard)

    def test_grace_setting_snapshot_late_and_school_midnight(self):
        api,client=self.api,self.client
        self.assertEqual(client.post('/api/login',json={'username':'admin','password':'test-admin-password'}).status_code,200)
        self.assertEqual(client.put('/api/settings',json={'lesson_grace_minutes':-1}).status_code,422)
        self.assertEqual(client.put('/api/settings',json={'lesson_grace_minutes':3}).status_code,200)
        opened=datetime(2025,12,25,21,58,tzinfo=timezone.utc)
        with patch.object(api,'utc_now',return_value=opened):
            created=client.post('/api/lessons',json={'title':'Midnight lesson','grade':'B'})
        self.assertEqual(created.status_code,200,created.text)
        lesson_id=created.json()['id']
        with api.database() as db:
            db.execute('INSERT INTO camera_devices(name,grade,secret_hash) VALUES(?,?,?)',('Pi B','B',api.token_hash('b'*43)))
        headers={'Authorization':'Bearer '+'b'*43}
        self.assertEqual(client.put('/api/settings',json={'lesson_grace_minutes':0}).status_code,200)
        lesson=client.get('/api/device/lesson',headers=headers).json()['lesson']
        self.assertEqual(lesson['grace_minutes'],3)
        self.assertEqual(lesson['opened'],api.utc_iso(opened))
        late=opened+timedelta(minutes=3,seconds=1)
        offset=timezone(timedelta(hours=5,minutes=30))
        payload={'event_id':'offset-event','lesson_id':lesson_id,'student_id':'s2','detected_at':late.astimezone(offset).isoformat()}
        result=client.post('/api/device/attendance',headers=headers,json=payload)
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(result.json()['status'],'Late')
        payload['detected_at']=late.isoformat()
        self.assertTrue(client.post('/api/device/attendance',headers=headers,json=payload).json()['duplicate'])
        lessons=client.get('/api/lessons',params={'day':'2025-12-25'}).json()['lessons']
        row=next(l for l in lessons if l['id']==lesson_id)
        self.assertEqual(row['students'][0]['status'],'Late')
        self.assertEqual(row['students'][0]['arrived'],api.utc_iso(late))
        calendar=client.get('/api/attendance-calendar',params={'month':'2025-12-25'}).json()
        self.assertEqual(next(d for d in calendar if d['day']=='2025-12-25')['late'],1)
        dashboard=client.get('/api/dashboard',params={'day':'2025-12-26'}).json()
        daily=next(s for s in dashboard['rows'] if s['id']=='s2')
        self.assertEqual((daily['status'],daily['arrival']),('Late',api.utc_iso(late)))
        with api.database() as db:
            db.execute('INSERT INTO attendance VALUES(?,?,?,?)', ('s2','2025-12-26','01:00:00','Present'))
        daily=next(s for s in client.get('/api/dashboard',params={'day':'2025-12-26'}).json()['rows'] if s['id']=='s2')
        self.assertEqual((daily['status'],daily['arrival']),('Late',api.utc_iso(late)))
        self.assertEqual(dashboard['lesson_grace_minutes'],0)
        # An older event replayed after the late event must preserve the first actual arrival.
        payload.update(event_id='earlier-event',detected_at=(opened+timedelta(minutes=3)).isoformat())
        self.assertEqual(client.post('/api/device/attendance',headers=headers,json=payload).json()['status'],'Present')
        self.assertEqual(api.utc_iso('2025-12-25T21:58:00'),api.utc_iso(opened))
        self.assertEqual(api.school_day('2025-12-25T22:01:00'),'2025-12-26')
        with patch.object(api,'utc_now',return_value=opened+timedelta(minutes=10)):
            self.assertEqual(client.post(f'/api/lessons/{lesson_id}/close').status_code,200)
        totals=client.get('/api/lesson-totals').json()
        self.assertEqual(next(r for r in totals if r['id']=='s2')['late'],0)

    def test_parent_invitation_links_only_selected_student_and_filters_all_views(self):
        api,client=self.api,self.client
        self.assertEqual(client.post('/api/login',json={'username':'admin','password':'test-admin-password'}).status_code,200)
        invite={'email':'parent1@example.test','role':'parent','scope':'s1','delivery':'link'}
        with patch.object(api,'PUBLIC_ORIGIN','http://testserver'):
            self.assertEqual(client.post('/api/invitations',json={**invite,'scope':''}).status_code,400)
            self.assertEqual(client.post('/api/invitations',json={**invite,'scope':'missing'}).status_code,400)
            response=client.post('/api/invitations',json=invite)
            self.assertEqual(response.status_code,200,response.text)
            token=response.json()['invite_url'].split('#invite=')[1]
            self.assertEqual(client.post('/api/invitations',json={**invite,'email':'other@example.test'}).status_code,409)
            details=client.post('/api/activation-info',json={'token':token}).json()
            self.assertEqual(details['student_name'],'First')
            self.assertEqual(client.post('/api/activate',json={'username':'wrong@example.test','password':'parent-password','token':token}).status_code,400)
            self.assertEqual(client.post('/api/activate',json={'username':invite['email'],'password':'parent-password','token':token}).status_code,200)
            self.assertEqual(client.post('/api/invitations',json={**invite,'email':'other@example.test'}).status_code,409)
            self.assertEqual(client.post('/api/invitations',json={**invite,'scope':'s2','email':'parent2@example.test','delivery':'email'}).status_code,422)
            response=client.post('/api/invitations',json={'scope':'s2','email':'parent2@example.test','role':'parent'})
            self.assertEqual(response.status_code,200,response.text)
            self.assertIn('#invite=',response.json()['invite_url'])
        arrival=api.utc_iso(self.detected)
        day=api.school_day(arrival)
        with api.database() as db:
            self.assertEqual(db.execute('SELECT guardian FROM students WHERE id=?',('s1',)).fetchone()[0],invite['email'])
            db.execute('INSERT INTO lesson_roster(lesson,student,arrived) VALUES(1,?,?)',('s3',arrival))
            db.execute('UPDATE lesson_roster SET arrived=? WHERE lesson=1 AND student=?',(arrival,'s1'))
            db.execute('UPDATE lessons SET closed=? WHERE id=1',(arrival,))
        with tempfile.TemporaryDirectory() as directory:
            fixture=Path(directory)/'g12-week13.json'
            fixture.write_text('{"A":[["1|Math|Teacher A"]],"B":[["1|Science|Teacher B"]]}',encoding='utf-8')
            with patch.object(api,'ROOT',Path(directory)), TestClient(api.app) as parent:
                login=parent.post('/api/login',json={'username':invite['email'],'password':'parent-password'})
                self.assertEqual(login.status_code,200,login.text)
                dashboard=parent.get('/api/dashboard',params={'day':day}).json()
                self.assertEqual([s['id'] for s in dashboard['linked_students']],['s1'])
                self.assertEqual([s['id'] for s in dashboard['rows']],['s1'])
                self.assertEqual(len(dashboard['activity']),1)
                sessions=parent.get('/api/lessons',params={'day':api.school_day(self.detected-timedelta(minutes=5))}).json()['lessons']
                self.assertEqual([s['id'] for s in sessions[0]['students']],['s1'])
                self.assertEqual([s['id'] for s in parent.get('/api/lesson-totals').json()],['s1'])
                self.assertEqual([s['id'] for s in parent.get('/api/subject-report').json()],['s1'])
                calendar=parent.get('/api/attendance-calendar',params={'month':day}).json()
                self.assertEqual(sum(row['present'] for row in calendar),1)
                self.assertEqual(list(parent.get('/api/timetable').json()),['A'])
                self.assertEqual(parent.get('/api/accounts').status_code,403)
                self.assertEqual(parent.get('/api/students/s3/photos').status_code,403)
                self.assertEqual(parent.get('/api/export').status_code,403)
                self.assertEqual(parent.post('/api/invitations',json=invite).status_code,403)

    def test_admin_can_link_existing_unlinked_parent_without_overwriting_another_parent(self):
        api,client=self.api,self.client
        self.assertEqual(client.post('/api/login',json={'username':'admin','password':'test-admin-password'}).status_code,200)
        email='unlinked@example.test'
        other='other-parent@example.test'
        with api.database() as db:
            db.executemany("INSERT INTO accounts(username,password,role) VALUES(?,?,'parent')",[(email,api.generate_password_hash('parent-password')),(other,api.generate_password_hash('parent-password'))])
            db.execute('UPDATE students SET guardian=? WHERE id=?',(other,'s1'))
        with TestClient(api.app) as parent:
            self.assertEqual(parent.post('/api/login',json={'username':email,'password':'parent-password'}).status_code,200)
            self.assertEqual(parent.get('/api/dashboard').json()['linked_students'],[])
            self.assertEqual(client.patch('/api/accounts/'+email,json={'role':'parent','enabled':True,'scope':'s1'}).status_code,409)
            self.assertEqual(client.patch('/api/accounts/'+email,json={'role':'parent','enabled':True,'scope':'s3'}).status_code,200)
            self.assertEqual(parent.get('/api/dashboard').status_code,401)
            self.assertEqual(parent.post('/api/login',json={'username':email,'password':'parent-password'}).status_code,200)
            self.assertEqual([s['id'] for s in parent.get('/api/dashboard').json()['linked_students']],['s3'])
            account=next(a for a in client.get('/api/accounts').json() if a['username']==email)
            self.assertEqual(account['scope'],'s3')
            self.assertEqual([s['id'] for s in account['linked_students']],['s3'])
            self.assertEqual(client.patch('/api/students/s2',json={'name':'Other class','grade':'B','guardian':email}).status_code,409)
            self.assertEqual(client.patch('/api/accounts/'+email,json={'role':'parent','enabled':True,'scope':'s2'}).status_code,200)
            self.assertEqual(parent.post('/api/login',json={'username':email,'password':'parent-password'}).status_code,200)
            self.assertEqual([s['id'] for s in parent.get('/api/dashboard').json()['linked_students']],['s2'])
            with api.database() as db:
                self.assertIsNone(db.execute('SELECT guardian FROM students WHERE id=?',('s3',)).fetchone()[0])
                self.assertEqual(db.execute('SELECT guardian FROM students WHERE id=?',('s1',)).fetchone()[0],other)

    def test_prepared_invitation_and_password_reset_are_shareable_links(self):
        api,client=self.api,self.client
        email='draft-link@example.test'
        self.assertEqual(client.post('/api/login',json={'username':'admin','password':'test-admin-password'}).status_code,200)
        with api.database() as db:
            db.execute("INSERT INTO invite_drafts(id,name,role,scope,email) VALUES(?,?,?,?,?)",
                       ('link-only-test','First','student','s1',email))
        with patch.object(api,'PUBLIC_ORIGIN','http://testserver'):
            response=client.post('/api/invite-drafts/link-only-test/link')
            self.assertEqual(response.status_code,200,response.text)
            token=response.json()['invite_url'].split('#invite=')[1]
            self.assertEqual(next(row for row in client.get('/api/invite-drafts').json() if row['id']=='link-only-test')['status'],'Link created')
            self.assertEqual(client.post('/api/activate',json={'username':email,'password':'student-password','token':token}).status_code,200)
            self.assertEqual(client.post('/api/accounts/admin/reset-link').status_code,400)
            with TestClient(api.app) as student:
                self.assertEqual(student.post('/api/login',json={'username':email,'password':'student-password'}).status_code,200)
                self.assertEqual(student.post('/api/accounts/'+email+'/reset-link').status_code,403)
            result=client.post('/api/accounts/'+email+'/reset-link')
            self.assertEqual(result.status_code,200,result.text)
            reset=result.json()['reset_url'].split('#reset=')[1]
            payload={'username':email,'password':'new-student-password','token':reset}
            self.assertEqual(client.post('/api/password-reset/complete',json=payload).status_code,200)
            self.assertEqual(client.post('/api/password-reset/complete',json=payload).status_code,400)
            with TestClient(api.app) as student:
                self.assertEqual(student.post('/api/login',json={'username':email,'password':'new-student-password'}).status_code,200)


class AdminConfigTests(unittest.TestCase):
    def test_existing_cutoff_database_migrates_to_session_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            database=str(Path(directory)/'legacy.db')
            with sqlite3.connect(database) as db:
                db.execute('CREATE TABLE settings(id INTEGER PRIMARY KEY, cutoff TEXT NOT NULL)')
                db.execute("INSERT INTO settings VALUES(1,'06:30')")
            db.close()
            with patch.dict(os.environ, {'LIVETRACE_DB':database,'LIVETRACE_ADMIN_EMAIL':'admin',
                                         'LIVETRACE_ADMIN_PASSWORD':'test-legacy-password','LIVETRACE_PUBLIC_ORIGIN':''}):
                spec=importlib.util.spec_from_file_location('legacy_policy_backend',Path(__file__).with_name('api.py'))
                backend=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(backend)
                with TestClient(backend.app) as client:
                    self.assertEqual(client.post('/api/login',json={'username':'admin','password':'test-legacy-password'}).status_code,200)
                    settings=client.get('/api/dashboard').json()
                    self.assertNotIn('cutoff',settings)
                    self.assertEqual(settings['lesson_grace_minutes'],10)
                    self.assertEqual(client.put('/api/settings',json={'lesson_grace_minutes':15}).status_code,200)
                with backend.database() as db:
                    self.assertEqual(tuple(db.execute('SELECT cutoff,lesson_grace_minutes FROM settings').fetchone()),('06:30',15))

    def test_temporary_http_origin_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            origin = 'http://192.0.2.10'
            settings = {'LIVETRACE_DB': str(Path(directory) / 'http.db'),
                        'LIVETRACE_ADMIN_EMAIL': 'admin',
                        'LIVETRACE_ADMIN_PASSWORD': 'test-http-password',
                        'LIVETRACE_PUBLIC_ORIGIN': origin}

            def load_backend(allow_http):
                with patch.dict(os.environ, {**settings, 'LIVETRACE_ALLOW_INSECURE_HTTP': allow_http}):
                    spec = importlib.util.spec_from_file_location('http_config_backend', Path(__file__).with_name('api.py'))
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module

            with self.assertRaises(RuntimeError):
                load_backend('0')
            backend = load_backend('1')
            with TestClient(backend.app, base_url=origin) as client:
                payload = {'username':'admin','password':'test-http-password'}
                self.assertEqual(client.post('/api/login', json=payload, headers={'Origin':'http://192.0.2.11'}).status_code, 403)
                response = client.post('/api/login', json=payload, headers={'Origin':origin})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertNotIn('Secure', response.headers['set-cookie'])
                self.assertEqual(client.get('/api/accounts').status_code, 200)

    def test_configured_email_and_password_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / 'admin.db')

            def load_backend(password):
                with patch.dict(os.environ, {'LIVETRACE_DB': database,
                                             'LIVETRACE_ADMIN_EMAIL': 'Owner@example.com',
                                             'LIVETRACE_ADMIN_PASSWORD': password,
                                             'LIVETRACE_PUBLIC_ORIGIN': ''}):
                    spec = importlib.util.spec_from_file_location('admin_config_backend', Path(__file__).with_name('api.py'))
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module

            first = load_backend('first-password')
            with TestClient(first.app) as client:
                login = client.post('/api/login', json={'username':'OWNER@example.com','password':'first-password'})
                self.assertEqual(login.status_code, 200, login.text)
                self.assertTrue(client.get('/api/accounts').json()[0]['protected'])
                self.assertEqual(client.patch('/api/accounts/owner@example.com', json={'enabled':False}).status_code, 403)
            second = load_backend('rotated-password')
            with TestClient(second.app) as client:
                self.assertEqual(client.post('/api/login', json={'username':'owner@example.com','password':'first-password'}).status_code, 401)
                self.assertEqual(client.post('/api/login', json={'username':'owner@example.com','password':'rotated-password'}).status_code, 200)
                self.assertEqual(len(client.get('/api/accounts').json()), 1)


if __name__ == '__main__':
    unittest.main()
