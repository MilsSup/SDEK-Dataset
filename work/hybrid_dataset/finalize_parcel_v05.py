from pathlib import Path
from collections import Counter
import argparse,json,shutil,hashlib

def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--parts',type=Path,nargs='+',required=True);a=p.parse_args();root=a.dataset.resolve();renders=root/'renders';renders.mkdir(exist_ok=True)
 records=[];runs=[]
 for i,folder in enumerate(a.parts):
  rows=json.loads((folder/'records.json').read_text(encoding='utf-8'));m=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
  assert len(rows)==24==m['images'],'Every final partition must contain 24 frames'
  runs.append(m)
  for r in rows:
   for file in [r['image'],*r['mask_files'].values()]:
    source=folder/file;dest=renders/file
    if dest.exists():assert digest(source)==digest(dest),'Conflicting render file'
    else:shutil.copy2(source,dest)
  blend=folder/'layered_parcel_example.blend'
  if blend.exists():shutil.copy2(blend,renders/f'layered_parcel_example_{i+1}.blend')
  records+=rows
 specs=json.loads((root/'specifications.json').read_text(encoding='utf-8'))
 assert len(records)==48 and len({r['scene_id'] for r in records})==48
 assert {r['scene_id'] for r in records}=={r['scene_id'] for r in specs['scenes']}
 records.sort(key=lambda r:r['scene_id']);dump(renders/'records.json',records)
 questions=[]
 for r in records:
  scene=json.loads((root/'scenes'/f"{r['scene_id']}.json").read_text(encoding='utf-8'));annotation=scene['label_stack']['annotation']
  for task in ['read_city','compare_city']:
   inputs={'image':'renders/'+r['image']}
   if task=='compare_city':inputs['manifest_destination']=r['manifest_city']
   answer=r['expected_answer']
   if task=='read_city' and answer is not None and answer!='недостаточно данных':answer=r['source_city']
   questions.append({'id':r['scene_id']+'_'+task,
    'instruction':annotation['read_city_question' if task=='read_city' else 'compare_question'],
    'inputs':inputs,'outputs':{'answer':answer,'annotation_status':r['expected_answer_status'],
        'evidence_mask':'renders/'+r['mask_files']['visible']},
    'meta':{'scene_id':r['scene_id'],'split':r['split'],'target_label_id':r['target_label_id'],
      'label_profile':r['label_profile'],'structure_variant':r['structure']['variant'],
      'source_city':r['source_city'],'legibility_reviewed':False,'synthetic':True,'version':'parcel-reuse-0.5'}})
 for split in ['train','validation','test']:
  rows=[r for r in questions if r['meta']['split']==split]
  (root/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 (root/'test_inputs_only.jsonl').write_text(''.join(json.dumps({k:r[k] for k in ['id','instruction','inputs']},ensure_ascii=False)+'\n' for r in questions if r['meta']['split']=='test'),encoding='utf-8')
 metrics={'version':'parcel-reuse-0.5','images':len(records),'scene_families':48,'instruction_records':len(questions),
  'image_resolution':records[0]['resolution'],'samples':records[0]['samples'],
  'split_images':dict(Counter(r['split'] for r in records)),
  'label_profiles':dict(Counter(r['label_profile'] for r in records)),
  'structure_variants':dict(Counter(r['structure']['variant'] for r in records)),
  'paper_layer_counts':dict(Counter(r['label_layers'] for r in records)),
  'cardboard_thickness_mm':sorted({r['structure']['cardboard_thickness_mm'] for r in records}),
  'gap_mm_min_max':[min(r['structure']['major_flap_gap_mm'] for r in records),max(r['structure']['major_flap_gap_mm'] for r in records)],
  'scenes_with_removed_cardboard':sum(bool(r['structure'].get('tears')) for r in records),
  'answers_withheld_images':sum(r['expected_answer'] is None for r in records),
  'generation_runs':runs,'timing_note':'Two concurrent Blender processes with six threads each; partition timings are kept separately.',
  'paid_api_calls':0,'uses_user_photos':False,'human_legibility_reviewed':False,'model_training_tested':False,'mechanical_calibration':False}
 dump(root/'metrics.json',metrics)
 source=root/'source';source.mkdir(exist_ok=True)
 here=Path(__file__).resolve().parent
 for name in ['render_parcel_v05.py','parcel_structure_v05.py','parcel_labels_v05.py','prepare_parcel_v05.py','validate_parcel_v05.py','build_viewer_v05.py','finalize_parcel_v05.py']:
  shutil.copy2(here/name,root/name)
 for name in ['structure_v05_probe.json','structure_v05_fine_tears_probe.json']:
  shutil.copy2(here/name,source/name)
 for name in ['boundary_probe.json','run_started.json']:
  shutil.copy2(here/'v05_render_parts'/name,source/name)
 original=here.parents[1]/'outputs/hybrid_logistics_dataset_v04'
 for name in ['requirements.txt','environment.json']:
  if (original/name).exists():shutil.copy2(original/name,root/name)
 gaps=metrics['gap_mm_min_max'];withheld=metrics['answers_withheld_images']
 readme=f'''# Серия 0.5: клапаны, надрывы и переклеенные этикетки

48 новых изображений, 48 семейств, 96 заданий. Разделение: 32 train, 8 validation,
8 test. Восемь сценариев этикеток — по шесть изображений. Эта серия хранится
отдельно от прежних 888 кадров. Маски и исходные текстуры не считаются фото.

Откройте **Просмотр упаковки.html** рядом с папками данных. Есть фильтры по
повреждениям бумаги, конструкции коробки и способу заклейки; можно смотреть
маски отдельно и открывать исходное изображение.

## Изменения конструкции

Коробка состоит из девяти отдельных панелей: четырёх стенок, дна, двух наружных
и двух внутренних клапанов. Картон имеет толщину 3 мм. Между наружными клапанами
оставлен реальный зазор; в этой серии от {gaps[0]:.1f} до {gaps[1]:.1f} мм.
У клапанов разные подъёмы и неровные края. В {metrics['scenes_with_removed_cardboard']}
сценах есть действительно удалённые участки картона с внутренней поверхностью
и открытой толщиной. Проба тонкой сетки разрыва использует 96 делений только
на рваных гранях. Такой разрыв аппроксимирован сеткой, не волокнистой механикой.

На коробке 4–6 слоёв: текущая и старая транспортные этикетки, служебные наклейки,
остатки бумаги и клея. Присутствуют оборванные края, отсутствующие куски бумаги,
стёртый текст, складки и приподнятые уголки. Скотч моделируется отдельными
прозрачными и непрозрачными лентами, в том числе с мостиками через зазоры.

На текущей этикетке напечатан крупный учебный идентификатор ACT. Вопрос прямо
называет его, поэтому не требуется угадывать, какую наклейку считать действующей.
Это экспериментальное обозначение, не стандарт СДЭК. Все города и идентификаторы
сгенерированы; старые и новые этикетки могут содержать разные направления.

## Эталон и ограничения

Сохранены пять масок: исходное поле, сохранившееся поле, видимая часть поля,
полный ACT-маркер и видимая часть маркера. Непрозрачная бумага и лента участвуют
в окклюзии; прозрачный скотч исключён из геометрической маски. Его блики не
доказывают читаемость и требуют отдельной визуальной оценки.

В {withheld} из 48 изображений ответ удерживается до проверки (`null`), поскольку
поле повреждено/перекрыто или недостаточно виден маркер. Служебное исходное
значение сохраняется только в meta. Модели передавайте instruction и inputs,
исключая outputs и meta. Даже неповреждённый эталон является известным значением
генератора, а не подтверждением человеческой читаемости.

Геометрия и маски проверяются программно. Фотореализм, поведение картона под
нагрузкой, промышленная пригодность и польза обучения на реальных фотографиях
не измерены. Снимки пользователя использованы только как ориентир и в серию
не включены. Платные генеративные API не использованы.

## Повторная генерация

Нужен Python 3.12 и бесплатные пакеты requirements.txt. Для рендера отдельно
установите бесплатный Blender (использован portable 4.5.15; бинарник не включён).
Команды из этой папки:

    python -m pip install -r requirements.txt
    python prepare_parcel_v05.py --out new_series --per-profile 6
    blender --background --python render_parcel_v05.py -- --dataset new_series --out new_series/renders --limit 48 --samples 12 --width 768 --height 640
    python validate_parcel_v05.py --dataset new_series --renders new_series/renders --expect 48

Для небольшого запуска --per-profile 1 даёт восемь сцен; --limit 8 и --expect 8
должны соответствовать ему. Новый выпуск создавайте в новой папке. Скрипт
подготовки сохраняет рецепты и текстуры; генерация не требует платной модели.
Текстуры картона собственные процедурные; библиотеки и Blender имеют свои
лицензии. Два .blend-примера в renders/ сохраняют упакованные текстуры.
'''
 (root/'README.md').write_text(readme,encoding='utf-8')
 print(json.dumps({'images':48,'instructions':96,'withheld':withheld,'paper_layers':metrics['paper_layer_counts']},ensure_ascii=False))

if __name__=='__main__':main()
