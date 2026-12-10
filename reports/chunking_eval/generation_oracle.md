# Generation evaluation (oracle)

Generator groq:openai/gpt-oss-120b, judge groq:openai/gpt-oss-20b.

| mode | strategy | n | correctness | faithfulness | citation_accuracy | completeness | correct_abstention | false_abstention | generation_failures | context_tokens | gen_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | oracle | 88 | 0.954 | 0.989 | 1.0 | 0.934 | 1.0 | 0.026 | 2 | 37 | 8734 |
