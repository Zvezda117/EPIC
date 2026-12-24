"""Change the fit radius while holding 55-degree output and sampling fixed."""

from support import run

if __name__ == "__main__":
    run("extended.csv", [(9, r) for r in (55, 60, 65, 70, 75)])
