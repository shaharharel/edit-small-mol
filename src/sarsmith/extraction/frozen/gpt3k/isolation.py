from pathlib import Path as P
import os,subprocess as sp
r=P("/private/tmp/readings.ZY1qTkaH")
a=r/'admin'
def isolate(n):
 d=r/n
 h=r/('home'+n)
 user=P.home()
 policy=f"""(version 1)(allow default)
 (deny file-read* file-write* (require-all (subpath "/private/tmp") (require-not (subpath "{d}")) (require-not (subpath "{h}")) (require-not (literal "{r}")) (require-not (literal "/private/tmp"))))
 (deny file-read-data (literal "{r}") (literal "/private/tmp"))
 (deny file-read* file-write* (subpath "{user}/Downloads") (subpath "{user}/Documents") (subpath "{user}/Desktop") (subpath "{user}/.codex/sessions") (subpath "{user}/.codex/archived_sessions") (subpath "{user}/.codex/memories") (subpath "{user}/.codex/log") (subpath "{user}/.codex/history.jsonl"))
 (deny file-write* (subpath "/Users"))
 """
 env={k:v for k,v in os.environ.items() if k in ('PATH','LANG','USER','LOGNAME','SHELL','HOME','TERM','LC_ALL','__CF_USER_TEXT_ENCODING')}
 env.update(CODEX_HOME=str(h),TMPDIR=str(h/'tmp'),PYTHONDONTWRITEBYTECODE='1')
 return d,h,['sandbox-exec','-p',policy],env
