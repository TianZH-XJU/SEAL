import json, re, statistics, collections
from pathlib import Path
root=Path(r"D:\experiment-tzh\research\acl100")
rows=json.loads((root/"corpus.json").read_text(encoding="utf-8"))
print("n",len(rows),"venues",collections.Counter(r["venue"] for r in rows))

def sents(t):
    t=re.sub(r"\s+"," ",t)
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+",t) if len(x.strip())>0]
def words(t): return re.findall(r"[A-Za-z][A-Za-z0-9'\-]*",t)

abs_stats=[]; intro_stats=[]
for r in rows:
    a=r.get("abstract","")
    ss=sents(a); ww=words(a)
    abs_stats.append({"n_sent":len(ss),"n_words":len(ww),"avg_sent":len(ww)/max(1,len(ss)),
                      "we":len(re.findall(r"\bwe\b",a,re.I)),"nums":len(re.findall(r"\d",a)),
                      "gap":len(re.findall(r"however|yet|remains|challenge|limited|lack|struggle|fail|difficult|overlook|underexplored",a,re.I)),
                      "method":len(re.findall(r"\bwe (propose|introduce|present|develop|design|build)|this paper (proposes|introduces|presents)",a,re.I)),
                      "result":len(re.findall(r"achiev|improv|outperform|reduc|speedup|gain|results show|experiments show|surpass|higher|lower",a,re.I)),
                      "novel":len(re.findall(r"\bnovel\b|\bfirst\b|\bnew\b",a,re.I))})
    t=r.get("first3pages","")
    # intro: from Introduction to Related Work/Background/2
    m=re.search(r"(?is)\b1\s+introduction\b|\bintroduction\b",t)
    if m:
        rest=t[m.end():]
        m2=re.search(r"(?is)\b(2\s+related work|related work|2\s+background|background)\b",rest)
        intro=rest[:m2.start()] if m2 else rest[:8000]
    else:
        intro=""
    intro=re.sub(r"\s+"," ",intro)
    iss=sents(intro); iw=words(intro)
    intro_stats.append({"n_sent":len(iss),"n_words":len(iw),"avg_sent":len(iw)/max(1,len(iss)),
                        "gap":len(re.findall(r"however|yet|remains|challenge|limited|lack|struggle|fail|difficult|overlook|underexplored|bottleneck",intro,re.I)),
                        "method":len(re.findall(r"\bwe (propose|introduce|present|develop|design|build)|this paper (proposes|introduces|presents)",intro,re.I)),
                        "result":len(re.findall(r"achiev|improv|outperform|reduc|speedup|gain|results show|experiments show|surpass",intro,re.I)),
                        "we":len(re.findall(r"\bwe\b",intro,re.I)),
                        "intro_chars":len(intro)})

def agg(d,key): return statistics.mean(x[key] for x in d)
print("abs avg", {k:round(agg(abs_stats,k),2) for k in ["n_sent","n_words","avg_sent","we","nums","gap","method","result","novel"]})
print("abs median", {k:round(statistics.median(x[k] for x in abs_stats),2) for k in ["n_sent","n_words","avg_sent"]})
print("intro avg", {k:round(agg(intro_stats,k),2) for k in ["n_sent","n_words","avg_sent","gap","method","result","we"]})
print("intro nonempty",sum(1 for x in intro_stats if x["intro_chars"]>500))
# move order per abstract
def classify(s):
    lo=s.lower()
    if re.search(r"however|yet|remains|challenge|limited|lack|struggle|fail|difficult|overlook|underexplored",lo): return "gap"
    if re.search(r"\bwe (propose|introduce|present|develop|design|build)|this paper (proposes|introduces|presents)",lo): return "method"
    if re.search(r"achiev|improv|outperform|reduc|speedup|gain|results show|experiments show|surpass|higher|lower",lo): return "result"
    return "setting"
orders=collections.Counter()
for r in rows:
    seq=[]
    for s in sents(r.get("abstract","")):
        c=classify(s)
        if not seq or seq[-1]!=c: seq.append(c)
    orders[" > ".join(seq)] += 1
print("top orders",orders.most_common(8))
# section keyword presence
keys=["introduction","related work","method","approach","experiment","results","analysis","ablation","conclusion","limitations"]
sec=collections.Counter()
for r in rows:
    t=r.get("first3pages","").lower()
    for k in keys:
        if k in t: sec[k]+=1
print("section presence first3",sec)
# save
out={"n":len(rows),"venues":dict(collections.Counter(r["venue"] for r in rows)),
     "abs_avg":{k:agg(abs_stats,k) for k in abs_stats[0]},
     "abs_median":{k:statistics.median(x[k] for x in abs_stats) for k in ["n_sent","n_words","avg_sent"]},
     "intro_avg":{k:agg(intro_stats,k) for k in intro_stats[0]},
     "top_orders":orders.most_common(12),"section_presence":dict(sec)}
(root/"analysis.json").write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf-8")
