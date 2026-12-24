#!/usr/bin/env python3
"""Build the arXiv source package for the preprint (main.tex).

Usage:  python make_arxiv.py [SOURCE_DIR] [OUT_DIR]
        SOURCE_DIR defaults to this script's folder (repo paper/), OUT_DIR to SOURCE_DIR/arxiv.

Steps
  1. Compile main.tex once with latexmk in a scratch copy to obtain main.bbl
     (arXiv does not run BibTeX; it needs the .bbl).
  2. Copy only the files main.tex actually inputs, plus yuehlabs.sty and main.bbl.
  3. Strip LaTeX comments (arXiv publishes the source): full-line comments are dropped,
     inline comments are cut back to a bare '%' so line-end spacing is unchanged.
  4. Add \\pdfoutput=1 as the first line, so arXiv uses pdfLaTeX.
  5. Compile the package in a clean folder with pdflatex only (no BibTeX), as arXiv will,
     and fail on any error, undefined reference or undefined citation.
  6. Write OUT_DIR/arxiv_source.tar.gz and OUT_DIR/arxiv_preview.pdf; list visible TODOs.
"""
import os, re, shutil, subprocess, sys, tarfile, tempfile

SRC = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(__file__))
OUT = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(SRC, "arxiv"))
TEX = "/Library/TeX/texbin"
ENV = dict(os.environ, PATH=TEX + os.pathsep + os.environ.get("PATH", ""))

INPUT_RE = re.compile(r"\\(?:input|tabinput)\{([^}]+)\}")
DATA_RE = re.compile(r"\{(figures/data/[^}]+\.dat)\}")
COMMENT_RE = re.compile(r"(?<!\\)%.*$")


def deps(path, seen):
    """Recursively collect files input from a .tex file."""
    rel = os.path.relpath(path, SRC)
    if rel in seen:
        return
    seen.add(rel)
    text = open(path, encoding="utf-8").read()
    text = "\n".join(COMMENT_RE.sub("", l) for l in text.splitlines())
    for m in INPUT_RE.findall(text):
        f = m if m.endswith(".tex") else m + ".tex"
        deps(os.path.join(SRC, f), seen)
    for m in DATA_RE.findall(text):
        seen.add(m)


def strip_comments(text):
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            continue
        new = COMMENT_RE.sub("%", line)
        out.append(new.rstrip() if not new.endswith("%") else new)
    return "\n".join(out) + "\n"


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True)


def main():
    # 1. .bbl from a scratch build
    scratch = tempfile.mkdtemp(prefix="arxiv_bbl_")
    shutil.copytree(SRC, os.path.join(scratch, "src"),
                    ignore=shutil.ignore_patterns("arxiv", "*.pdf", ".git"))
    r = run(["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"], os.path.join(scratch, "src"))
    bbl = os.path.join(scratch, "src", "main.bbl")
    if not os.path.exists(bbl):
        sys.exit("latexmk did not produce main.bbl:\n" + r.stdout[-2000:])

    # 2. collect files
    files = set()
    deps(os.path.join(SRC, "main.tex"), files)
    files |= {"yuehlabs.sty"}
    stage = os.path.join(OUT, "source")
    shutil.rmtree(stage, ignore_errors=True)
    for rel in sorted(files):
        dst = os.path.join(stage, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if rel.endswith((".tex", ".sty")):
            text = strip_comments(open(os.path.join(SRC, rel), encoding="utf-8").read())
            if rel == "main.tex":
                text = "\\pdfoutput=1\n" + text
            open(dst, "w", encoding="utf-8").write(text)
        else:
            shutil.copy2(os.path.join(SRC, rel), dst)
    shutil.copy2(bbl, os.path.join(stage, "main.bbl"))

    # 5. clean compile, pdflatex only
    test = tempfile.mkdtemp(prefix="arxiv_test_")
    shutil.copytree(stage, os.path.join(test, "p"))
    for _ in range(3):
        r = run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], os.path.join(test, "p"))
    log = open(os.path.join(test, "p", "main.log"), encoding="latin-1").read()
    problems = [l for l in log.splitlines()
                if l.startswith("!") or "undefined" in l.lower() and ("Reference" in l or "Citation" in l)]
    if r.returncode != 0 or problems:
        sys.exit("Clean compile failed:\n" + "\n".join(problems[:20]) + "\n" + r.stdout[-1500:])

    # 6. archive, preview, TODO report
    os.makedirs(OUT, exist_ok=True)
    tgz = os.path.join(OUT, "arxiv_source.tar.gz")
    with tarfile.open(tgz, "w:gz") as t:
        for root, _, fs in os.walk(stage):
            for f in sorted(fs):
                full = os.path.join(root, f)
                t.add(full, arcname=os.path.relpath(full, stage))
    shutil.copy2(os.path.join(test, "p", "main.pdf"), os.path.join(OUT, "arxiv_preview.pdf"))
    pages = re.search(r"Output written on main.pdf \((\d+) pages", log)
    todos = []
    for root, _, fs in os.walk(stage):
        for f in fs:
            if f.endswith(".tex"):
                for i, l in enumerate(open(os.path.join(root, f), encoding="utf-8"), 1):
                    for m in re.finditer(r"\\TODO\{([^}]*)\}", l):
                        todos.append(f"{os.path.relpath(os.path.join(root, f), stage)}:{i}: {m.group(1)}")
    print(f"Package: {tgz} ({os.path.getsize(tgz)/1024:.0f} KB, {sum(len(fs) for _,_,fs in os.walk(stage))} files)")
    print(f"Clean pdflatex compile: OK, {pages.group(1) if pages else '?'} pages")
    print("Visible TODOs (resolve before upload):" if todos else "No TODOs left.")
    for t in todos:
        print("  " + t)


if __name__ == "__main__":
    main()
