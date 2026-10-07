# Getting the SkillCorner open data

The repository never contains data. Clone the two SkillCorner open-data
repositories and fetch their Git LFS objects (the tracking files are stored
with LFS; a plain ZIP download gives 133-byte pointer files instead of data):

```bash
git lfs install
git clone https://github.com/SkillCorner/opendata.git            data/opendata
git clone https://github.com/SkillCorner/opendata-basketball.git data/opendata-basketball
```

Without `git-lfs`, each tracking file can be fetched directly:

```
https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/<id>/<id>_tracking_extrapolated.jsonl
https://media.githubusercontent.com/media/SkillCorner/opendata-basketball/main/data/matches/<id>/<id>_tracking_data.jsonl.gz
```

Then point the scripts at the two `data/matches` folders (see `scripts/README.md`).
