import hashlib
import hmac
import os
import secrets
import time
from collections import defaultdict, deque
from datetime import timedelta, timezone
from fastapi import HTTPException
from sqlalchemy import delete, select
from .db import AuthSession, Session, User, utc

COOKIE='vision_session'
HOURS=8

def password_hash(password,salt=None):
    salt=salt or secrets.token_hex(16)
    derived=hashlib.scrypt(password.encode('utf-8'),salt=bytes.fromhex(salt),n=2**14,r=8,p=2,dklen=32).hex()
    return salt+':'+derived

def verify(passwd, saved):
    salt=saved.split(':',1)[0] if saved else '00'*16
    return hmac.compare_digest(password_hash(passwd,salt),saved or '!'*97)

def fingerprint(token): return hashlib.sha256(token.encode()).hexdigest()

def bootstrap():
    with Session.begin() as s:
        name=os.getenv('VISION_ADMIN_USER','admin'); pwd=os.getenv('VISION_ADMIN_PASSWORD','')
        if not s.scalar(select(User.id).limit(1)):
            if not (1<=len(name)<=80 and 12<=len(pwd)<=256):
                raise RuntimeError('Set VISION_ADMIN_PASSWORD to 12–256 characters before first boot.')
            s.add(User(username=name,password_hash=password_hash(pwd),role='admin'))
        s.execute(delete(AuthSession).where(AuthSession.expires<utc()))

def login(name,pwd):
    with Session.begin() as s:
        user=s.scalar(select(User).where(User.username==name))
        if not verify(pwd,user.password_hash if user else None) or user is None:
            raise HTTPException(401,'Invalid username or password')
        token=secrets.token_urlsafe(32)
        s.execute(delete(AuthSession).where(AuthSession.expires<utc()))
        s.add(AuthSession(token_hash=fingerprint(token),user_id=user.id,expires=utc()+timedelta(hours=HOURS)))
        return user,token

def current(token):
    if not token or len(token)>100: return None
    with Session() as s:
        row=s.get(AuthSession,fingerprint(token))
        if row and row.expires.replace(tzinfo=timezone.utc)>utc(): return s.get(User,row.user_id)
    return None

def logout(token):
    if token:
        with Session.begin() as s: s.execute(delete(AuthSession).where(AuthSession.token_hash==fingerprint(token)))

class Limiter:
    def __init__(self): self.hits={}
    def allow(self,key,limit,seconds):
        t=time.monotonic()
        if len(self.hits)>=2048 and key not in self.hits:
            for k,(q,window) in list(self.hits.items()):
                if not q or q[-1]<t-window: self.hits.pop(k,None)
            if len(self.hits)>=2048: return False
        q,_=self.hits.setdefault(key,(deque(),seconds))
        while q and q[0] <= t-seconds: q.popleft()
        if len(q)>=limit: return False
        q.append(t); return True
