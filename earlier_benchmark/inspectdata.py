import zipfile as z,collections,shutil,hashlib
with z.ZipFile('bulk.zip') as a,open('TomatoDataset.zip','wb') as f:shutil.copyfileobj(a.open(a.namelist()[0]),f)
assert hashlib.file_digest(open('TomatoDataset.zip','rb'),'sha256').hexdigest()=='5a2182a17a995dbc4c08a78611901ad3b28920eb29225858d83d394177f06c1f'
a=z.ZipFile('TomatoDataset.zip');print(len(a.namelist()),a.namelist()[:3]);print(collections.Counter(i.rsplit('/',1)[0] for i in a.namelist()).most_common(26))
