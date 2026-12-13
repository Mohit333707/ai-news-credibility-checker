# Sample API requests

Start the server first (see README), then:

## Check one article

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "SHOCKING secret miracle cure banned by doctors!!! Share before it is deleted!"}'
```

## Check several headlines at once

```bash
curl -X POST http://127.0.0.1:8000/api/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Officials said the metro line will open in March after safety trials.", "Miracle herb regrows hair in three days, doctors stunned!!!"]}'
```

## Model details

```bash
curl http://127.0.0.1:8000/api/model-info
```
