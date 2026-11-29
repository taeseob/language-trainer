"""`python -m trainer_proto`로 실행할 때의 입구. 명령은 cli.py에 있다."""

import sys

from .cli import main

sys.exit(main())
