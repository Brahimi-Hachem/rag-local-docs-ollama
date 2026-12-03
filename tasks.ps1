param([Parameter(Position=0)][ValidateSet("setup","lint","test")][string]$Task = "test")
switch ($Task) {
  "setup" { py -3.12 -m venv .venv; .\.venv\Scripts\python -m pip install -e ".[dev]" }
  "lint"  { .\.venv\Scripts\ruff check . }
  "test"  { .\.venv\Scripts\ruff check .; .\.venv\Scripts\python -m pytest }
}
