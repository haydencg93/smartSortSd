"""Generate the Smart Sort Training / Validation / Testing HTML report with thumbnails.

Writes the HTML, a thumbnails/ folder beside it, and a .zip holding both. Every
image row is embedded in the HTML, so no CSV has to be loaded by hand. Extract the
whole zip before opening the HTML.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

ML_ROOT = Path(__file__).resolve().parents[2]

CATEGORIES = ["Cardboard", "Electronics", "Glass", "Paper", "Trash",
              "Plastic Container", "Aluminum Can", "Other materials"]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def safe_json(value) -> str:
    return json.dumps(value, separators=(",", ":")).replace("<", "\\u003c")


def display_name(text: str) -> str:
    """Original file name with internal sub-category words replaced by their reporting category."""
    name = str(text).replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"(?i)(plastic|carrier|bin|shopping|garbage|grocery)[ _-]*bags?", "trash", name)
    name = re.sub(r"(?i)light[ _-]*bulbs?", "item", name)
    return re.sub(r"(?i)batter(y|ies)", "electronics", name)


def image_index(data_root: Path) -> dict[str, dict]:
    index = {}
    for rec in read_json(data_root / "source_manifest.json").get("records", []):
        path = data_root / rec["split"] / rec["label"] / rec["file"]
        origin = display_name(rec.get("origin", ""))
        index[f"IMG-{Path(rec['file']).stem[:12].upper()}"] = {
            "path": path, "name": origin, "source": display_name(rec.get("source", ""))}
    return index


def source_list(data_root: Path) -> list[dict]:
    found = []
    def visit(item):
        if not isinstance(item, dict):
            return
        credit = item.get("attribution") or ""
        if isinstance(credit, dict):
            credit = "; ".join(str(v) for v in credit.values())
        found.append({"name": display_name(item.get("folder") or item.get("name") or "source"),
                      "license": str(item.get("license", "")), "url": str(item.get("source_url", "")),
                      "credit": str(credit)})
        for child in item.get("inherited_sources") or []:
            visit(child)
    for source in read_json(data_root / "source_manifest.json").get("sources", []):
        visit(source)
    return found


def make_thumbnail(source: Path, target: Path) -> bool:
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.thumbnail((192, 152))
            image.save(target, "JPEG", quality=75, optimize=True)
        return True
    except OSError:
        return False


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


TEMPLATE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Sort — Training, Validation and Testing Report</title><style>
body{font:15px system-ui,Segoe UI,sans-serif;color:#182437;background:#f4f7fb;max-width:1500px;margin:22px auto;padding:0 18px}
h1{margin-bottom:6px}.notice{background:#fff9e9;border-left:4px solid #d89c19;padding:14px;border-radius:6px;line-height:1.55}
section,.tile,.card{background:#fff;padding:16px;border-radius:12px;box-shadow:0 2px 10px #1724370b}section{margin:18px 0}
.stats{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}.tile{min-width:140px;border:1px solid #e6ebf2}.tile strong{display:block;font-size:24px;margin-top:5px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:14px 0}.card{border:1px solid #e6ebf2}.card h3{margin:0 0 6px}.big{font-size:23px;font-weight:700}
.bar{display:flex;height:13px;border-radius:8px;overflow:hidden;background:#cf3535;margin:10px 0}.bar i{background:#16833a}
.scroll{overflow:auto;max-height:800px}table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:8px;border-bottom:1px solid #e0e5ec;text-align:left;white-space:nowrap}th{background:#e8eef7;position:sticky;top:0}
.diag{background:#dff4e5;font-weight:700}td img{width:92px;height:76px;object-fit:contain}td small{display:block;max-width:260px;white-space:normal;overflow-wrap:anywhere;color:#657187}
select,input,button{padding:7px;margin:4px}.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}svg{width:100%;background:#fff;border:1px solid #e6ebf2;border-radius:8px}nav a{margin-right:14px}
</style></head><body>
<h1>Smart Sort — Training, Validation and Testing Report</h1>
<p><nav><a href="#training">Training</a><a href="#validation">Validation</a><a href="#testing">Testing</a><a href="#models">Model comparison</a></nav></p>
<p class="notice">Accuracy, precision, recall and F1 use the reporting categories. Loss is the model's cross-entropy loss. Test images were not used for training, early stopping or model selection. Keep the <b>thumbnails</b> folder beside this file.</p>
<div id="overview" class="stats"></div>
<p>Model shown in Training and Validation: <select id="arch"></select></p>
<section id="training"><h2>Training</h2><p>Each original training photo is re-scored once after every epoch without random augmentation.</p><div class="body"></div></section>
<section id="validation"><h2>Validation</h2><p>Validation performance guides learning-rate reductions and the choice of saved checkpoint. Monitoring validation accuracy helps determine when to stop training: training stops once performance has not improved for a set number of epochs, after the minimum number of epochs.</p><p id="stopping" class="notice"></p><div class="body"></div></section>
<section id="testing"><h2>Testing</h2><div id="testCards" class="stats"></div><h3>Each category: correct vs incorrect</h3><div id="testClasses" class="grid"></div>
<h3>Confusion matrix</h3><div class="scroll"><table id="matrix"></table></div><h3>ROC curves (one category against the rest)</h3><div id="roc" class="charts"></div>
<p><small>mAP here is mean average precision for image classification, not object-detection mAP at IoU.</small></p><h3>All test images</h3><div id="testImages"></div></section>
<section id="models"><h2>Model comparison (validation only)</h2><div id="compare"></div></section>
<footer><h3>Image sources and licences</h3><ul id="licences"></ul><p>Non-commercial project. Thumbnails keep the licence of their source dataset; images under CC-BY-NC-SA-4.0 (such as RealWaste) require attribution, non-commercial use and sharing alike.</p></footer>
<script>
const D=__DATA__,C=D.categories,$=s=>document.querySelector(s);
const esc=v=>String(v??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct=v=>v==null?'—':(100*v).toFixed(1)+'%',num=(v,d=4)=>v==null?'—':Number(v).toFixed(d),mean=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null;
const tile=(l,v)=>`<div class="tile">${l}<strong>${v}</strong></div>`;
const table=(h,rows)=>`<div class="scroll"><table><thead><tr>${h.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const opts=(v,all)=>(all?`<option value="all">${all}</option>`:'')+v.map(x=>`<option value="${esc(x)}">${esc(x)}</option>`).join('');
const photo=id=>{const m=D.images[id]||{};return `${m.thumb?`<a href="thumbnails/${id}.jpg"><img loading="lazy" src="thumbnails/${id}.jpg" alt="${id}"></a>`:'(no image)'}<small>${esc(m.name)}<br>${esc(m.source)}</small>`};
function chart(title,xs,ys){const p=ys.filter(v=>v!=null);if(!p.length)return'';const lo=Math.min(...p),hi=Math.max(...p),n=xs.length;
 const pts=ys.map((v,i)=>`${50+(n>1?i/(n-1):.5)*530},${190-(hi>lo?(v-lo)/(hi-lo):.5)*150}`);
 return `<svg viewBox="0 0 600 220"><text x="12" y="20">${title}</text><text x="4" y="44" font-size="11">${hi<.01?hi.toExponential(1):hi.toFixed(3)}</text><text x="4" y="192" font-size="11">${lo<.01?lo.toExponential(1):lo.toFixed(3)}</text><polyline fill="none" stroke="#2563aa" stroke-width="2" points="${pts.join(' ')}"/>${pts.map((q,i)=>`<circle r="3" fill="#2563aa" cx="${q.split(',')[0]}" cy="${q.split(',')[1]}"><title>Epoch ${xs[i]}: ${num(ys[i])}</title></circle>`).join('')}<text x="50" y="212" font-size="11">epoch ${xs[0]}</text><text x="520" y="212" font-size="11">epoch ${xs[n-1]}</text></svg>`}
function pager(host,head,items,render,cats,text){let page=0;const size=100;
 host.innerHTML=`<label>Category <select class="c">${opts(cats,'All')}</select></label><label>Outcome <select class="o"><option value="all">All</option><option value="correct">Correct</option><option value="incorrect">Incorrect</option></select></label><input class="q" placeholder="Search ID or file name"><button class="p">Previous</button><button class="n">Next</button><span class="s"></span><div class="t"></div>`;
 const q=s=>host.querySelector(s);function draw(){const f=items.filter(x=>(q('.c').value==='all'||x.actual===q('.c').value)&&(q('.o').value==='all'||(q('.o').value==='correct')===x.correct)&&text(x).toLowerCase().includes(q('.q').value.toLowerCase()));
 const pages=Math.max(1,Math.ceil(f.length/size));page=Math.min(Math.max(page,0),pages-1);q('.s').textContent=` ${f.length} of ${items.length} images · page ${page+1} of ${pages}`;q('.t').innerHTML=table(head,f.slice(page*size,(page+1)*size).map(render))}
 for(const s of ['.c','.o','.q'])q(s).addEventListener('input',()=>{page=0;draw()});q('.p').onclick=()=>{page--;draw()};q('.n').onclick=()=>{page++;draw()};draw()}
function section(split){const arch=$('#arch').value,key=split==='training'?'train':'val',host=$(`#${split} .body`);
 const E=D.epochs.filter(r=>r.architecture===arch).sort((a,b)=>a.epoch-b.epoch),xs=E.map(r=>r.epoch);
 host.innerHTML=`<p>Epochs completed: <b>${E.length}</b></p><label>Epoch <select class="e">${opts(xs,'All epochs together')}</select></label><div class="stats sum"></div><div class="charts">${[['loss','Loss'],['accuracy','Accuracy'],['precision_macro','Precision'],['recall_macro','Recall'],['f1_macro','F1-score']].map(([k,l])=>chart(l,xs,E.map(r=>r[key+'_'+k]))).join('')}${chart('Learning rate (classifier)',xs,E.map(r=>r.learning_rate_head))}</div>
 <h3>Epoch by epoch</h3>${table(['Epoch','Loss','Accuracy','Precision','Recall','F1','LR (backbone)','LR (classifier)'],E.map(r=>[r.epoch,num(r[key+'_loss']),pct(r[key+'_accuracy']),pct(r[key+'_precision_macro']),pct(r[key+'_recall_macro']),pct(r[key+'_f1_macro']),Number(r.learning_rate_backbone).toExponential(2),Number(r.learning_rate_head).toExponential(2)]))}
 <h3>Loss and accuracy by category</h3><div class="grid cls"></div><h3>Image by image</h3><div class="img"></div>`;
 const sel=host.querySelector('.e');function draw(){const ep=sel.value,all=ep==='all',rows=all?E:E.filter(r=>String(r.epoch)===ep);
  host.querySelector('.sum').innerHTML=[['Loss',num(mean(rows.map(r=>r[key+'_loss'])))],['Accuracy',pct(mean(rows.map(r=>r[key+'_accuracy'])))],['Precision',pct(mean(rows.map(r=>r[key+'_precision_macro'])))],['Recall',pct(mean(rows.map(r=>r[key+'_recall_macro'])))],['F1-score',pct(mean(rows.map(r=>r[key+'_f1_macro'])))]].map(([l,v])=>tile(all?l+' (mean)':l,v)).join('');
  const K=D.classEpochs.filter(r=>r.architecture===arch&&r.split===split&&(all||String(r.epoch)===ep));
  host.querySelector('.cls').innerHTML=C.filter(c=>K.some(r=>r.category===c)).map(c=>{const g=K.filter(r=>r.category===c),m=k=>mean(g.map(r=>r[k]));return `<div class="card"><h3>${c}</h3><div class="big">${pct(m('accuracy'))} accuracy</div><div class="bar"><i style="width:${100*m('accuracy')}%"></i></div>Loss mean ${num(m('loss'))}<br>Loss median ${num(m('loss_median'))}<br>Middle half ${num(m('loss_p25'))} – ${num(m('loss_p75'))}<br>Range ${num(Math.min(...g.map(r=>r.loss_min)))} – ${num(Math.max(...g.map(r=>r.loss_max)))}<br>Precision ${pct(m('precision'))} · Recall ${pct(m('recall'))} · F1 ${pct(m('f1'))}<br>${g[0].support} images</div>`}).join('');
  const store=(D.history[arch]||{})[split]||{};
  const items=Object.entries(store).map(([id,v])=>{const a=C[v.a],t=all?v.e:v.e.filter(r=>String(r[0])===ep);if(!t.length)return null;const last=t[t.length-1],right=t.filter(r=>r[1]===v.a).length;return{id,actual:a,pred:C[last[1]],loss:mean(t.map(r=>r[2])),conf:mean(t.map(r=>r[3])),right,n:t.length,correct:last[1]===v.a}}).filter(Boolean);
  pager(host.querySelector('.img'),['ID','Image','Actual',all?'Predicted (last epoch)':'Predicted',all?'Epochs correct':'Result',all?'Mean loss':'Loss',all?'Mean confidence':'Confidence'],items,x=>[x.id,photo(x.id),x.actual,x.pred,all?`${x.right} / ${x.n}`:(x.correct?'Correct':'Incorrect'),num(x.loss),pct(x.conf)],C.filter(c=>items.some(x=>x.actual===c)),x=>x.id+' '+(D.images[x.id]||{}).name)}
 sel.onchange=draw;draw()}
function roc(label){const P=D.test.rows.map(r=>[r.scores[label],r.actual===label?1:0]).sort((a,b)=>b[0]-a[0]),pos=P.filter(p=>p[1]).length,neg=P.length-pos;if(!pos||!neg)return'';let t=0,f=0;const pts=['40,200'];P.forEach((p,i)=>{p[1]?t++:f++;if(!P[i+1]||P[i+1][0]!==p[0])pts.push(`${40+180*f/neg},${200-180*t/pos}`)});
 return `<svg viewBox="0 0 240 240"><text x="40" y="14" font-size="12">${label}: AUC ${num((D.test.metrics.auc_roc_by_category||{})[label],3)}</text><path d="M40 20V200H220" fill="none" stroke="#999"/><path d="M40 200L220 20" stroke="#ccc" stroke-dasharray="4"/><polyline fill="none" stroke="#2563aa" stroke-width="2" points="${pts.join(' ')}"/><text x="80" y="220" font-size="10">False positive rate</text><text transform="translate(28 160) rotate(-90)" font-size="10">True positive rate</text></svg>`}
function testing(){const t=D.test.metrics;$('#testCards').innerHTML=[['Accuracy',pct(t.accuracy)],['Precision',pct(t.precision_macro)],['Recall (sensitivity)',pct(t.recall_macro)],['F1-score',pct(t.f1_macro)],['AUC-ROC',num(t.auc_roc_macro_ovr,3)],['mAP',num(t.map_macro_ovr,3)]].map(x=>tile(...x)).join('');
 $('#testClasses').innerHTML=Object.entries(t.per_category||{}).map(([c,v])=>`<div class="card"><h3>${c}</h3><div class="big">${pct(v.accuracy)} accuracy</div><div class="bar"><i style="width:${100*v.accuracy}%"></i></div>✓ ${v.correct_count} / ${v.support} correct<br>✗ ${v.incorrect_count} / ${v.support} incorrect<br>Precision ${pct(v.precision)} · Recall ${pct(v.recall)} · F1 ${pct(v.f1)}<br>AUC-ROC ${num(v.auc_roc_ovr,3)} · Average precision ${num(v.average_precision,3)}<br>Mean loss ${num(v.loss)}</div>`).join('');
 const m=t.confusion_matrix;if(m)$('#matrix').innerHTML=`<tr><th>Actual / Predicted</th>${m.columns_predicted.map(x=>`<th>${x}</th>`).join('')}</tr>`+m.rows_actual.map((r,i)=>`<tr><th>${r}</th>${m.values[i].map((v,j)=>`<td class="${i===j?'diag':''}">${v}</td>`).join('')}</tr>`).join('');
 $('#roc').innerHTML=(t.categories||[]).map(roc).join('');
 pager($('#testImages'),['ID','Image','Actual','Predicted','Result','Confidence','Loss'],D.test.rows,x=>[x.id,photo(x.id),x.actual,x.pred,x.correct?'Correct':'Incorrect',pct(x.conf),num(x.loss)],t.categories||[],x=>x.id+' '+(D.images[x.id]||{}).name)}
const archs=[...new Set(D.epochs.map(r=>r.architecture))],chosen=D.selection.selected_architecture||archs[0];$('#arch').innerHTML=opts(archs);$('#arch').value=chosen;
function show(){const a=$('#arch').value,m=D.selection.candidates?.find(c=>c.architecture===a)||{},n=D.epochs.filter(r=>r.architecture===a).length;
 $('#stopping').textContent=`${a}: ${n} epochs completed; best checkpoint at epoch ${m.best_epoch??'—'}. `+(D.stop.patience?`Allowed range ${D.stop.min}–${D.stop.max} epochs; patience ${D.stop.patience} epochs without a new best validation F1 or accuracy. `:'')+(D.stop.max&&n<D.stop.max?'Training stopped early.':'Training ran to the maximum.');section('training');section('validation')}
$('#licences').innerHTML=D.sources.map(s=>`<li>${esc(s.name)} — ${esc(s.license)} ${esc(s.url)} ${esc(s.credit)}</li>`).join('');
$('#arch').onchange=show;show();testing();
$('#overview').innerHTML=tile('Selected model',esc(chosen))+tile('Test accuracy',pct(D.test.metrics.accuracy))+tile('Test F1',pct(D.test.metrics.f1_macro))+tile('Test images',D.test.rows.length);
$('#compare').innerHTML=(D.screening.length?'<h3>Short screening run</h3>'+table(['Model','Epochs','F1','Accuracy','CPU ms/image'],D.screening.map(r=>[esc(r.architecture),r.screen_epochs,pct(r.validation_macro_f1),pct(r.validation_accuracy),num(r.cpu_batch1_latency_ms,1)])):'')+'<h3>Full training</h3>'+table(['Model','Epochs','Best epoch','F1','Accuracy','CPU ms/image','Selected'],(D.selection.candidates||[]).map(r=>[esc(r.architecture),r.completed_epochs,r.best_epoch,pct(r.val_macro_f1),pct(r.val_accuracy),num(r.cpu_batch1_latency_ms,1),r.architecture===chosen?'✓':'']))+'<p><small>CPU timing is from the training machine, not your local computer.</small></p>';
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ML_ROOT / "reports" / "training")
    parser.add_argument("--data", type=Path, default=ML_ROOT / "data")
    parser.add_argument("--output", type=Path, default=ML_ROOT / "reports" / "training" / "SmartSort_Training_Report.html")
    args = parser.parse_args()
    run = args.run_dir
    index = image_index(args.data)
    if not index:
        parser.error(f"No image records in {args.data / 'source_manifest.json'}; pass --data")
    position = {label: i for i, label in enumerate(CATEGORIES)}

    epochs = read_csv(run / "epoch_metrics.csv")
    for row in epochs:
        row.pop("train_per_class", None), row.pop("val_per_class", None)
        for key in row:
            if key != "architecture":
                row[key] = number(row[key])
    class_epochs = read_csv(run / "class_epoch_metrics.csv")
    for row in class_epochs:
        for key in row:
            if key not in ("architecture", "split", "category"):
                row[key] = number(row[key])

    history, used = {}, set()
    image_csv = run / "epoch_image_metrics.csv"
    if image_csv.is_file():
        with image_csv.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                split = history.setdefault(row["architecture"], {}).setdefault(row["split"], {})
                item = split.setdefault(row["image_id"], {"a": position[row["actual_category"]], "e": []})
                item["e"].append([int(row["epoch"]), position[row["predicted_category"]],
                                  round(float(row["loss"]), 4), round(float(row["confidence"]), 3)])
                used.add(row["image_id"])

    metrics = read_json(run / "test_metrics.json")
    test_rows = []
    for row in read_csv(run / "test_predictions.csv"):
        test_rows.append({"id": row["image_id"], "actual": row["actual_category"],
                          "pred": row["predicted_category"], "conf": float(row["confidence"]),
                          "loss": float(row["loss"]), "correct": row["correct"] == "1",
                          "scores": {c: round(float(row.get(f"score_{c}") or 0), 6)
                                     for c in metrics.get("categories", [])}})
        used.add(row["image_id"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    thumbs = args.output.parent / "thumbnails"
    thumbs.mkdir(exist_ok=True)
    images, missing = {}, 0
    for image_id in sorted(used):
        rec = index.get(image_id)
        ok = bool(rec) and make_thumbnail(rec["path"], thumbs / f"{image_id}.jpg")
        missing += not ok
        images[image_id] = {"name": rec["name"] if rec else "", "source": rec["source"] if rec else "", "thumb": ok}

    selection = read_json(run / "architecture_selection.json")
    stored = read_json(run / "smart_sort_classifier.metrics.json")
    data = {"categories": CATEGORIES, "epochs": epochs, "classEpochs": class_epochs, "history": history,
            "images": images, "sources": source_list(args.data), "selection": selection, "screening": selection.get("screening", []),
            "stop": {"min": stored.get("min_epochs"), "max": stored.get("max_epochs"),
                     "patience": stored.get("early_stop_patience")},
            "test": {"metrics": metrics, "rows": test_rows}}
    args.output.write_text(TEMPLATE.replace("__DATA__", safe_json(data)), encoding="utf-8")

    archive = args.output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(args.output, args.output.name)
        for image_id, meta in images.items():
            if meta["thumb"]:
                z.write(thumbs / f"{image_id}.jpg", f"thumbnails/{image_id}.jpg")
    print(f"Generated {args.output} and {archive}: {len(images)} images, {missing} without thumbnail")


if __name__ == "__main__":
    main()
