import modal
app=modal.App('lewam-host-counter-probe')
@app.function(image=modal.Image.debian_slim(python_version='3.11'),cpu=.25,memory=256,timeout=30,scaledown_window=2)
def probe():
    from pathlib import Path
    result={}
    for name in ['smaps_rollup','smaps','status']:
        path=Path('/proc/self')/name
        if path.exists():
            lines=path.read_text().splitlines()
            result[name]=[line for line in lines if line.startswith(('Pss:','Rss:','VmRSS:','PPid:'))][:16]
    return result
@app.local_entrypoint()
def main():
    import json
    from pathlib import Path
    call=probe.spawn()
    try:
        result=call.get(timeout=90)
    except BaseException:
        call.cancel(terminate_containers=True)
        raise
    path=Path('/home/hero/lewam_richer/lewam/experiments/rich_supervision/evidence/modal_connection/host_counter_probe.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
