# Reuse the chatbot for another product

The chatbot code has no product names in it. A new product needs **documents plus three config edits**. After
that, website changes are picked up automatically.

| File in this folder | Where it goes |
|---|---|
| `knowledge_base_template.yaml` | paste the block under `knowledge_bases:` in `config/knowledge_bases.yaml` |
| `product_template.yaml` | copy to `config/products/<product_id>.yaml` (file name = `product_id`) |
| `automation.env` | add the lines to `.env`; enter the keys and secrets yourself, never commit them |

## Steps

1. Put the product's documents in `knowledge_bases/<name>/` (PDF, DOCX, MD, TXT, HTML, CSV, XLSX).
2. Add the knowledge base entry (folder, approved Q&A file, routing keywords).
3. Add the product file. Change every value marked `# <- CHANGE`, especially `sources.sitemaps` and
   `allowed_domains`, which tell it which website to watch.
4. Turn on the automation switches in `.env` and restart the API. If the product file is invalid, start-up stops
   with a clear error.
5. Index once and test:
   ```bash
   python -m ingestion.cli sync --kb <name>
   python -m ingestion.cli list-kbs
   ```
   Embed on the website: `<script src=".../widget.js" data-product="<product_id>"></script>`

## What then happens automatically

- **Every day** the product's sitemap is read, and new pages are added. Each page is checked every 6 hours.
- **Changed** pages only are re-indexed. Unchanged ones are skipped at no cost.
- **Removed** pages are retired after 2 missed checks.
- Cached answers for the product are cleared, and approved answers that cite a changed page go to the review queue.
- **Instant updates:** set `WEBHOOK_SECRET` and call `POST /api/v1/webhooks/content-updated` from your CMS when
  you publish.
- **Every night** retrieval is re-scored and test questions (`evals/<product_id>.jsonl`) are answered. Alerts go
  out by email or Slack if quality drops.

## Optional

- `evals/<product_id>.jsonl`: test questions for the quality gate and the nightly check.
- Approved answers: upload a CSV in the admin page, or approve answers from the review queue.
- Full quality report (132-question style):
  `python -m evaluation.run_evaluation --dataset <your csv> --judge nli`

The full architecture is in `Chatbot_Automated_Architecture.pdf` / `.html`.
