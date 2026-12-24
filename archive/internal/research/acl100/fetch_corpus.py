import json, re, subprocess, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
base=Path(r"C:\Users\zyc\AppData\Local\Temp\opencode")
root=Path(r"D:\experiment-tzh\research\acl100")
venues={"acl":"ACL 2025","emnlp":"EMNLP 2025","naacl":"NAACL 2025","eacl":"EACL 2024"}
items=[]
for key,venue in venues.items():
    j=json.loads((base/f"acl100_{key}.json").read_text(encoding="utf-8"))
    for it in j["items"]:
        pid=it["href"].strip("/").replace("/","_")
        items.append({"id":pid,"venue":venue,"href":it["href"],"title":it["title"],
                      "url":"https://aclanthology.org"+it["href"]})
(root/"items.json").write_text(json.dumps(items,indent=2,ensure_ascii=False),encoding="utf-8")

def get(url, timeout=45):
    req=urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0 (research corpus)"})
    return urllib.request.urlopen(req, timeout=timeout).read()

def one(it):
    pid=it["id"]
    try:
        html=get(it["url"]).decode("utf-8","ignore")
        m=re.search(r'<div class="card-body acl-abstract">(.*?)</div>', html, re.S)
        abstract=""
        if m:
            abstract=re.sub(r"\s+"," ",re.sub(r"<[^>]+>"," ",m.group(1))).strip()
            abstract=re.sub(r"^Abstract\s*","",abstract)
        pdf=root/"pdfs"/(pid+".pdf")
        if not pdf.exists():
            pdf.write_bytes(get("https://aclanthology.org/"+pid+".pdf"))
        txt=subprocess.check_output(["pdftotext","-f","1","-l","3","-layout",str(pdf),"-"], stderr=subprocess.DEVNULL).decode("utf-8","ignore")
        (root/"texts"/(pid+".txt")).write_text(txt,encoding="utf-8")
        return {"id":pid,"venue":it["venue"],"title":it["title"],"url":it["url"],
                "abstract":abstract,"first3pages":txt[:60000]}
    except Exception as e:
        return {"id":pid,"venue":it["venue"],"title":it["title"],"url":it["url"],
                "abstract":"","first3pages":"","error":str(e)[:200]}

rows=[]
with ThreadPoolExecutor(max_workers=4) as ex:
    futs={ex.submit(one,it):it for it in items}
    for i,f in enumerate(as_completed(futs),1):
        r=f.result(); rows.append(r)
        print(i,r["id"],"err" if r.get("error") else "ok",flush=True)
rows.sort(key=lambda r: r["id"])
(root/"corpus.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf-8")
print("done",len(rows),"errors",sum(1 for r in rows if r.get("error")))
