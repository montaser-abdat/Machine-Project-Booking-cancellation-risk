# AI assistance log

Tool: Claude (Anthropic), used through the Claude app. The commits carry the author name "Claude" because the AI wrote them.

| Date | What the AI did | Checked by the AI | Checked by the student |
|---|---|---|---|
| 2026-12-22 | Read the brief and the nine course slide decks, inspected the empty project folder, the dataset and the empty GitHub repository | Slides without text were viewed as images | [ ] |
| 2026-12-22 | Read the data paper and wrote the leakage audit, data dictionary and methodology decisions | Compared with development data | [ ] |
| 2026-12-22 | Wrote all code in `src/`, `experiments/`, `app_pages/`, `scripts/` and `tests/` | Automated tests | [ ] |
| 2026-12-22 | Ran the first tuning, experiments and model selection (SVM) | Results saved | [ ] |
| 2026-12-22 | Prepared the final 2017 evaluation and asked for confirmation. **The student did not approve it and ordered an independent audit instead** | - | Student decision |
| 2026-12-22 | Ran the audit, found two errors in its own earlier design (validation cohort, `customer_type`), corrected them and reran everything. New selection: Random Forest | Second code path without project code, 13 diagnostics, regression tests | [ ] |
| 2026-12-22 | Built the Streamlit application and viewed every page in a browser. Fixed clipped tables and a page-loading error | Screenshots, app tests | [ ] |

## Errors made by the AI and corrected
- Reported a 21.5 % saving that came mostly from bookings cancelled before the model existed.
- Used `customer_type`, whose value is probably updated later.
- Told the student during the audit that the travel-agent code improves the model. A test on eight time folds did not confirm it, and the statement was withdrawn.
- Did not run anything on the student's own computer: all results come from a cloud workspace.

## Who contributed what
- **Student:** topic, dataset, cost assumptions, time periods, detailed requirements, the decision to stop the final test and demand an audit.
- **AI:** research, code, experiments, figures, documents.
- **Still to be done by the student:** read and run the code, verify results, practise the changes for the defense, complete `INDIVIDUAL_CONTRIBUTION.md`.
