/* Fixed local OCR only. No reference strings are supplied to the worker. */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { createWorker } = require('./ocr_runtime/node_modules/tesseract.js');
const here = __dirname;
const out = path.resolve(here, '../../outputs/parcel_optical_v11');
const sha = p => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const read = p => JSON.parse(fs.readFileSync(p, 'utf8'));
async function main() {
  const fixture = process.argv.includes('--fixture');
  const jobsFile = fixture ? path.join(here,'fixture_jobs.json') : path.join(out,'word_ocr_jobs.json');
  const output = fixture ? path.join(here,'fixture_result.jsonl') : path.join(out,'word_ocr_raw_results.jsonl');
  if(fs.existsSync(output)) throw new Error('Frozen OCR output already exists. Do not rerun to select a better score.');
  const jobs = read(jobsFile).jobs;
  const protocol = read(path.join(out,'word_ocr_protocol.json'));
  if(!fixture && read(jobsFile).protocol_sha256 !== sha(path.join(out,'word_ocr_protocol.json'))) throw new Error('Protocol hash mismatch');
  const model = read(path.join(here,'ocr_model/manifest.json'));
  for(const f of model.files) if(sha(path.join(here,'ocr_model',f.name))!==f.sha256) throw new Error('Model hash mismatch');
  const trace = { phase:'FIXED_LOCAL_OCR_STARTED',started_utc:new Date().toISOString(),fixture,
    jobs_sha256:sha(jobsFile),protocol_sha256:sha(path.join(out,'word_ocr_protocol.json')),
    ocr_code_sha256:sha(__filename),node:process.version,
    package_version:require('./ocr_runtime/node_modules/tesseract.js/package.json').version,
    model_manifest_sha256:sha(path.join(here,'ocr_model/manifest.json')),workers:2,
    reset_each_job:true,network_image_uploads:0,finetuning:false };
  const tracePath = fixture ? path.join(here,'fixture_trace.json') : path.join(out,'word_ocr_trace.json');
  fs.writeFileSync(tracePath,JSON.stringify(trace,null,2)+'\n');
  let cursor=0,completed=0;const start=Date.now();
  async function runWorker() {
    const worker=await createWorker('rus',1,{
      langPath:path.join(here,'ocr_model'),gzip:false,cacheMethod:'none',
      cachePath:path.join(here,'ocr_model'),
      corePath:path.join(here,'ocr_runtime/node_modules/tesseract.js-core'),
      workerPath:path.join(here,'ocr_runtime/node_modules/tesseract.js/src/worker-script/node/index.js'),
    },protocol.initial_config);
    try {
      while(cursor<jobs.length) {
        const job=jobs[cursor++];if(sha(job.image)!==job.sha256) throw new Error('Input hash mismatch: '+job.id);
        await worker.reinitialize('rus',1,protocol.initial_config);
        await worker.setParameters({...protocol.parameters,tessedit_pageseg_mode:String(job.psm)});
        const tic=Date.now();const result=await worker.recognize(job.image,{}, {text:true,tsv:true,blocks:true});
        const row={...job,text:result.data.text,confidence:result.data.confidence,
          tsv:result.data.tsv,seconds:(Date.now()-tic)/1000};
        fs.appendFileSync(output,JSON.stringify(row)+'\n');completed++;
        if(completed%10===0||fixture) process.stdout.write(JSON.stringify({completed,of:jobs.length})+'\n');
      }
    } finally { await worker.terminate(); }
  }
  await Promise.all([runWorker(),runWorker()]);
  trace.phase='FIXED_LOCAL_OCR_COMPLETED';trace.completed_utc=new Date().toISOString();
  trace.rows=completed;trace.seconds=(Date.now()-start)/1000;trace.output_sha256=sha(output);
  fs.writeFileSync(tracePath,JSON.stringify(trace,null,2)+'\n');
  process.stdout.write(JSON.stringify({status:trace.phase,rows:completed,seconds:trace.seconds})+'\n');
}
main().catch(e=>{process.stderr.write(String(e.stack||e)+'\n');process.exitCode=1;});
