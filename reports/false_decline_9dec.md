# False-decline evaluation (9dec)

no-LLM fallback used on 0% of turns (max 10%).

- False-decline rate: **3.3%** (target < 5%)
- False-answer rate: **0.0%** (target 0%)
- Labelled general answers: 9

| Kind | Turns | False declines | False answers | General answers |
|---|---|---|---|---|
| follow_up | 26 | 3.8% | - | 0 |
| general_concept | 18 | 5.6% | - | 7 |
| out_of_domain | 8 | - | 0.0% | 0 |
| reworded | 16 | 0.0% | - | 2 |

## Wrong decisions

| Case | Turn | Question | Expected | Got | Answer |
|---|---|---|---|---|---|
| G04 | 1 | What are the benefits of cloud computing? | answer | refusal | Sapphirus and LearningChain can help you with accounts and login, student certificate verification, fees and payments, p |
| F05 | 2 | can I undo that? | answer | refusal | I don't have confirmed information on that. Let me connect you with our support team: email info@sapphirus.in or call +9 |
