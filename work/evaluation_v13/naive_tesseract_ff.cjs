/* Fixed local full-frame Tesseract.js baseline on the 25 real PVZ images (no manual crops). */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { createWorker } = require('../evaluation_v11/ocr_runtime/node_modules/tesseract.js');

const ROOT = path.resolve(__dirname, '../..');
const ANN_PATH = path.join(ROOT, 'private/sdek_experiment_v13/annotations_frozen.json');
const OUT_PATH = path.join(ROOT, 'private/sdek_experiment_v13/tesseract_ff_baseline.json');

const sha = p => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');

async function main() {
  if (fs.existsSync(OUT_PATH)) {
    throw new Error('Frozen baseline already exists');
  }
  const ann = JSON.parse(fs.readFileSync(ANN_PATH, 'utf8'));
  const modelDir = path.join(ROOT, 'work/evaluation_v11/ocr_model');
  const worker = await createWorker('rus', 1, {
    langPath: modelDir,
    gzip: false,
    cacheMethod: 'none',
    cachePath: modelDir,
    corePath: path.join(ROOT, 'work/evaluation_v11/ocr_runtime/node_modules/tesseract.js-core'),
    workerPath: path.join(ROOT, 'work/evaluation_v11/ocr_runtime/node_modules/tesseract.js/src/worker-script/node/index.js'),
  });

  const rows = [];
  for (const r of ann.rows) {
    const imgPath = path.join(ROOT, r.image);
    if (sha(imgPath) !== r.source_sha256) throw new Error('SHA mismatch: ' + r.id);
    await worker.reinitialize('rus', 1);
    await worker.setParameters({ tessedit_pageseg_mode: '11', user_defined_dpi: '150' });
    const res = await worker.recognize(imgPath);
    const text = (res.data.text || '').replace(/\s+/g, ' ').trim();
    const tokens4 = text.match(/\b\d{4}\b/g) || [];
    rows.push({
      id: r.id,
      group: r.split_group,
      expected: r.text,
      any_4digit_found: tokens4,
      exact_token_present_in_fullframe_text: tokens4.includes(r.text),
      raw_text_len: text.length,
    });
  }
  await worker.terminate();
  const hits = rows.filter(x => x.exact_token_present_in_fullframe_text).length;
  fs.writeFileSync(OUT_PATH, JSON.stringify({
    engine: 'Tesseract.js 7.0.0 rus PSM11 native orientation',
    images: rows.length,
    exact_token_found_anywhere: hits,
    rows,
  }, null, 2) + '\n');
  console.log(JSON.stringify({ status: 'TESSERACT_FF_DONE', hits, total: rows.length }));
}

main().catch(e => { console.error(e); process.exitCode = 1; });
