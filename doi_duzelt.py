import os
os.chdir(r"C:\Dev\BioSegv2.0")
eski, yeni = "10.5281/zenodo.24110426", "10.5281/zenodo.24110425"
for p in ("README.md", "CITATION.cff"):
    t = open(p, encoding="utf-8").read()
    n = t.count(eski)
    open(p, "w", encoding="utf-8", newline="").write(t.replace(eski, yeni))
    print(p, n, "yer değişti")