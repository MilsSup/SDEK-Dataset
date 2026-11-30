from pathlib import Path
import argparse,json

PROFILES={'multilabel_overlap':'Наклейки внахлёст','relabel_old_residue':'Старая бумага под новой',
 'label_torn_edge':'Оборванный край этикетки','label_field_rip':'Разрыв по тексту',
 'label_scuffed':'Потёртое поле этикетки','label_creased':'Складки и поднятый угол бумаги',
 'heavy_retape':'Много слоёв скотча','all_mixed':'Смешанный износ'}
STRUCTURES={'sealed_seam':'Стык закрытых клапанов','uneven_flaps':'Неровно закрытые клапаны',
 'lifted_corner':'Приподнятый край клапана','side_tear':'Надрыв стенки','corner_tear':'Оторванный угол',
 'retaped_tear':'Надрыв и повторная заклейка','heavy_reuse':'Повторно использованная коробка'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);a=p.parse_args();root=a.dataset.resolve()
 rows=json.loads((root/'renders/records.json').read_text(encoding='utf-8'));items=[]
 for r in rows:
  scene=json.loads((root/'scenes'/f"{r['scene_id']}.json").read_text(encoding='utf-8'));stack=scene['label_stack'];st=r['structure']
  items.append({'id':r['scene_id'],'image':'renders/'+r['image'],'profile':r['label_profile'],'structure':st['variant'],
   'split':r['split'],'tape':scene['tape_profile'],'target':r['target_label_id'],'registry':r['manifest_city'],
   'question':stack['annotation']['compare_question'],'answer':r['expected_answer'],
   'masks':{k:'renders/'+v for k,v in r['mask_files'].items()},
   'details':{'Щель между клапанами, мм':round(st['major_flap_gap_mm'],1),'Толщина картона, мм':st['cardboard_thickness_mm'],
    'Вырванных участков картона':len(st.get('tears',[])),'Слоёв этикеток и остатков бумаги':r['label_layers'],
    'Участков скотча в рендере':r['tape_meshes'],'Условие эталона':r['expected_answer_status'],
    'Маски поля и маркера':r['field_visibility'],'Размер коробки, мм':[round(x,1) for x in scene['box_size_mm']]}})
 for r in items:
  assert (root/r['image']).is_file()
  for path in r['masks'].values():assert (root/path).is_file()
 data=json.dumps(items,ensure_ascii=False).replace('<','\\u003c')
 page=r'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Повторно заклеенные коробки</title>
<style>:root{font:16px Arial,sans-serif;color:#1b343a;background:#f5f7f7}*{box-sizing:border-box}body{margin:0}main{max-width:1420px;margin:auto;padding:28px}h1{font-size:29px;margin:0 0 12px}.lead{max-width:1160px;line-height:1.5;color:#52656b}.filters{display:flex;gap:9px;flex-wrap:wrap;margin:24px 0}button,select{font:inherit;color:inherit;border:1px solid #b6c8c9;border-radius:5px;background:#fff;padding:9px 12px;cursor:pointer}.body{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(280px,1fr);gap:24px}.image{min-height:450px;background:#fff;border:1px solid #d7e0e0;display:grid;place-items:center}.image img{max-width:100%;width:100%;max-height:720px;object-fit:contain}h2{font-size:22px;margin:0 0 16px}p{line-height:1.5}.muted{font-size:14px;color:#65777a}pre{max-height:330px;background:white;padding:12px;font:12px monospace;overflow:auto;white-space:pre-wrap}.answer{font-size:20px;color:#276d57;font-weight:bold}a{color:#276d57}.gallery{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:20px}.card{padding:0;overflow:hidden;text-align:left}.card img{width:100%;aspect-ratio:1.2;object-fit:contain;background:white}.card span{display:block;padding:12px;min-height:60px}[hidden]{display:none!important}@media(max-width:850px){main{padding:16px}.body{grid-template-columns:1fr}.gallery{grid-template-columns:repeat(2,minmax(0,1fr))}}</style>
<main><h1>Наклейки, скотч и раскрытые стыки</h1><p class="lead" id="summary"></p>
<p class="lead">У коробок отдельные стенки и клапаны с толщиной картона. Надрывы удаляют материал, а наклейки и скотч располагаются отдельными слоями снаружи. Вопрос называет конкретную этикетку по маркеру ACT.</p>
<div class="filters"><select id="profile"><option value="">Все этикетки</option></select><select id="structure"><option value="">Все конструкции</option></select><select id="tape"><option value="">Любая заклейка</option></select><select id="split"><option value="">Все части</option></select><select id="view"><option value="rgb">Изображение</option><option value="full">Исходная область поля</option><option value="intact">Сохранившееся поле</option><option value="visible">Видимая часть поля</option><option value="anchor_visible">Видимая часть ACT-маркера</option></select><button id="prev">Назад</button><button id="next">Далее</button><span id="count"></span></div>
<div class="body"><div class="image"><img id="photo" alt="Синтетическая коробка с наклейками и скотчем"></div><section><h2 id="heading"></h2><p class="muted" id="meta"></p><p id="question"></p><p id="registry"></p><details id="truth"><summary>Эталон и параметры сцены</summary><p class="answer" id="answer"></p><pre id="details"></pre></details><p class="muted">Это эталон генератора. Читаемость людьми и качество распознавания ещё не измерены. Геометрическая маска не оценивает блики и разборчивость текста.</p><a id="original" target="_blank">Открыть исходное изображение</a></section></div>
<h2 style="margin-top:32px">Примеры новых сценариев</h2><div id="gallery" class="gallery"></div>
<p class="muted"><a href="README.md">Состав серии и команды воспроизведения</a>. Всё открывается с диска; отправки фотографий на сервер нет.</p></main><script>
const DATA=__DATA__,PROFILES=__PROFILES__,STRUCTURES=__STRUCTURES__,$=id=>document.getElementById(id);let filtered=DATA.slice(),index=0;
const filters=['profile','structure','tape','split'];const tapes={clear_cross:'Прозрачный крест',patchwork:'Разные полосы скотча',overwrap:'Многократная обмотка'};
for(const k of filters){for(const v of [...new Set(DATA.map(r=>r[k]))].sort()){const o=document.createElement('option');o.value=v;o.textContent=k==='profile'?(PROFILES[v]||v):k==='structure'?(STRUCTURES[v]||v):k==='tape'?(tapes[v]||v):v;$(k).append(o)}$(k).onchange=filter;}
function filter(){filtered=DATA.filter(r=>filters.every(k=>!$(k).value||$(k).value===r[k]));index=0;update()}
function update(){const r=filtered[index];$('count').textContent=filtered.length?(index+1)+' / '+filtered.length:'0 / 0';$('truth').open=false;if(!r){$('photo').removeAttribute('src');$('heading').textContent='Нет таких сочетаний';$('question').textContent='';$('registry').textContent='';$('meta').textContent='';$('answer').textContent='';$('details').textContent='';$('original').hidden=true;return;}$('original').hidden=false;const mode=$('view').value;$('photo').src=mode==='rgb'?r.image:r.masks[mode];$('original').href=$('photo').src;$('heading').textContent=PROFILES[r.profile]||r.profile;$('meta').textContent=(STRUCTURES[r.structure]||r.structure)+' · '+(tapes[r.tape]||r.tape)+' · '+r.split;$('question').textContent=r.question;$('registry').textContent='Реестр: '+r.registry;$('answer').textContent=r.answer===null?'Эталон удержан: требуется проверка повреждённого или перекрытого поля':r.answer;$('details').textContent=JSON.stringify(r.details,null,2)}
$('view').onchange=update;$('prev').onclick=()=>{if(filtered.length){index=(index-1+filtered.length)%filtered.length;update()}};$('next').onclick=()=>{if(filtered.length){index=(index+1)%filtered.length;update()}};
$('summary').textContent='Новая серия: '+DATA.length+' синтетических изображений. Восемь сценариев этикеток сочетаются с разными стыками, надрывами и заклейкой.';
for(const profile of Object.keys(PROFILES)){const pool=DATA.filter(r=>r.profile===profile);const r=pool.find(r=>r.structure==='retaped_tear'||r.structure==='heavy_reuse')||pool[0];if(!r)continue;const b=document.createElement('button');b.className='card';const im=document.createElement('img');im.src=r.image;im.loading='lazy';const text=document.createElement('span');text.textContent=PROFILES[profile];b.append(im,text);b.onclick=()=>{for(const k of filters)$(k).value='';$('view').value='rgb';filtered=DATA.slice();index=filtered.findIndex(x=>x.id===r.id);update();window.scrollTo({top:0,behavior:'smooth'})};$('gallery').append(b)}
const preferred=DATA.findIndex(r=>r.profile==='all_mixed'&&r.structure==='retaped_tear');if(preferred>=0)index=preferred;update();
</script></html>'''
 (root/'Просмотр упаковки.html').write_text(page.replace('__DATA__',data).replace('__PROFILES__',json.dumps(PROFILES,ensure_ascii=False)).replace('__STRUCTURES__',json.dumps(STRUCTURES,ensure_ascii=False)),encoding='utf-8')
 (root/'viewer_items.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'images':len(items)},ensure_ascii=False))

if __name__=='__main__':main()
