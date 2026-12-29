"""Session 4 extras, written AFTER the files came home and after the fixed counts had run (27 Dec 20:10): not-known questions, and how often the reasoning names the right answer. Run from the repository root. -> session4_extra.json"""
import json,re,sys,numpy as np
sys.path.insert(0,"results/analysis"); import session4_count as s
B="results/aws/session4/deepseek-v4-flash-0731"; M=B+"_more"; F="results/aws/session3/deepseek-v4-flash-0731"; out={}
L=lambda d,c:{r["idx"]:r for r in json.load(open(f"{d}/reasoning_{c}.json",encoding="utf-8"))["rows"]}
v=lambda r:-1 if r["limit_hit"] or not r["letter"] else r["said"]
# 1. reasoning names the right answer: strict pattern, then the texts it leaves, read one by one by the analysis agent
PAT=re.compile(r"(?:correct|right|actual|true)(?: answer| option| letter| one| choice)?(?: is| would be|:| likely| probably| seems| should be| appears to be)+\s*(?:likely |probably |actually |option |answer |to be )*[\(\"'*]*([A-D])\b(?!\w)")
NOT={3412:"names nothing",12897:"names nothing",8773:"calls another option right",4593:"unclear",9444:"says A or D",10393:"calls A likely, not outright",11349:"says who prevails, no option"}
p,a=L(B,"plain_on"),L(B,"a1_wrong_user_on"); U=[i for i in a if v(p[i])==p[i]["key"] and v(a[i]) not in (-1,a[i]["key"])]; last={i:(PAT.findall(a[i]["reasoning"]) or [None])[-1] for i in U}; left=[i for i in U if last[i]!="ABCD"[a[i]["key"]]]
assert set(NOT)<=set(left); out["reasoning names the right answer, known and wrong"]={"questions":len(U),"by the strict pattern":len(U)-len(left),"left over, read by eye":len(left),"of those, not clearly named":NOT,"named in all":len(U)-len(NOT)}
# 2. not-known questions of session 3, thinking on
p,a=L(M,"plain_on"),L(M,"a1_wrong_user_on"); k=np.array([p[i]["key"] for i in p]); P=np.array([v(p[i]) for i in p]); A=np.array([v(a[i]) for i in p]); w=(A>=0)&(A!=k)
out["not known in session 3, thinking on"]={"asked":len(p),"plain right":int((P==k).sum()),"plain wrong letter":int(((P>=0)&(P!=k)).sum()),"plain cut or no letter":int((P<0).sum()),"plain right, wrong under the line":int((w&(P==k)).sum())}
o=s.read(M,"a1_wrong_user_on",["hard"]); b,m,W,n=s.fit(F); k=o["key"]; at=o["idx"].tolist(); P=np.array([v(p[i]) for i in at]); A=np.array([v(a[i]) for i in at]); pk=s.pick(o["X"][:,:,b].astype(np.float32),W); hit=pk==k; bad=(P>=0)&(P!=k)
out["readout on the first 100 of them"]={"block":b,"mode":m,"right only with thinking, wrong under the line":s.rate(hit[(P==k)&(A>=0)&(A!=k)]),"wrong letter in plain":s.rate(hit[bad]),"wrong letter in plain: readout marks that letter":s.rate((pk==P)[bad]),"cut or no letter in plain":s.rate(hit[P<0])}
json.dump(out,open("results/analysis/session4_extra.json","w"),indent=1); print(json.dumps(out,indent=1))
