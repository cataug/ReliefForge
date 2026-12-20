from .cli import main
from .core import log
try:
    main()
except KeyboardInterrupt:
    log("Interrupted. Checkpoints preserved; rerun the same command.")
    raise SystemExit(130)
