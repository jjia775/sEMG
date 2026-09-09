import concurrent.futures, json, pathlib, urllib.request, urllib.parse, re, zipfile, time
ROOT=pathlib.Path(__file__).resolve().parent
PAGE='https://ninapro.hevs.ch/instructions/DB2.html'
def download(url):
    name=url.rsplit('/',1)[-1]; target=ROOT/name; partial=ROOT/(name+'.part')
    if not target.exists():
        size=int(urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60).headers['Content-Length'])
        offset=partial.stat().st_size if partial.exists() else 0
        while offset<size:
            end=min(offset+32*1024*1024,size)-1
            for attempt in range(8):
                try:
                    req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{end}'})
                    with urllib.request.urlopen(req,timeout=90) as response:
                        if response.status!=206: raise RuntimeError('Range unsupported')
                        block=response.read()
                    if len(block)!=end-offset+1: raise RuntimeError('Incomplete range')
                    break
                except Exception:
                    if attempt==7: raise
                    time.sleep(5)
            with partial.open('ab') as f: f.write(block)
            offset=end+1
        partial.rename(target)
    with zipfile.ZipFile(target) as z:
        if z.testzip(): raise RuntimeError(f'CRC failure: {name}')
        members=[{'name':i.filename,'bytes':i.file_size} for i in z.infolist()]
    print(f'VERIFIED {name} {target.stat().st_size:,} bytes',flush=True)
    return {'url':url,'file':name,'bytes':target.stat().st_size,'zip_crc_verified':True,'members':members}
if __name__=='__main__':
    html=urllib.request.urlopen(PAGE,timeout=60).read().decode()
    (ROOT/'source.html').write_text(html,encoding='utf-8')
    urls=list(dict.fromkeys(urllib.parse.urljoin(PAGE,h) for h in re.findall(r'href=[\"\']([^\"\']+\.zip)[\"\']',html)))
    assert len(urls)==40
    results=[]
    print('Downloading 40 packages using ranged requests, 12 workers',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for future in concurrent.futures.as_completed([ex.submit(download,u) for u in urls]):
            results.append(future.result())
            (ROOT/'manifest.json').write_text(json.dumps({'source':PAGE,'verified_packages':len(results),'packages':results},indent=2),encoding='utf-8')
    print(f'COMPLETE {len(results)} packages {sum(x["bytes"] for x in results):,} bytes',flush=True)

