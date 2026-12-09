# وضعیت اجرای Master Development Plan

این سند وضعیت واقعی اجرا، آزمون‌ها، محدودیت‌ها و مسیر بازگشت پروژه را ثبت می‌کند. هیچ اطلاعاتی از `.env` یا اعتبارنامه‌ها در این سند ثبت نمی‌شود.

## وضعیت کلی

- تاریخ شروع: 2026-12-08
- محیط: Python 3.13.7 در `.venv`
- پایگاه داده تولید: بدون جایگزینی، حذف یا reindex مخرب
- وضعیت فعلی: In Progress
- آخرین checkpoint: بازبینی V2.1 در حال اجرا؛ عنوان‌های Verified در گزارش تاریخی زیر به معنی تکمیل همه الزامات نیستند.

## بازبینی اجرایی V2.1 — مرجع وضعیت جاری

گزارش مراحل پایین تاریخچه اجرای قبلی است. موفقیت تست‌های کوچک، شمارش chunk، یا بازیابی با بردار خودِ chunk، کیفیت بازیابی سؤال طبیعی یا آمادگی محصول را اثبات نمی‌کند. وضعیت‌های قبلی Phase 03 تا 15 تا تکمیل آزمون‌های واقعی **Partially Implemented** محسوب می‌شوند؛ Phase 01 تست رگرسیون دارد و Phase 02 همچنان به اعتبارسنجی سطح ادعا و اجرای واقعی نیاز دارد.

- تصویرِ بدون LaTeX در chunker قبلی chunk فرمول ایجاد نمی‌کرد؛ عبارت قبلی «نگهداری تصویر» فقط درباره بعضی adapterها بود، نه کل pipeline.
- backup قبلی از نظر تعداد نقاط بررسی شده، ولی اخذ قفل انحصاری هنگام کپی مستند نیست؛ آن را backup سازگارِ اثبات‌شده نمی‌نامیم.
- retrieval قبلی BM25 نبود؛ reranker قبلی cross-encoder نبود؛ evidence report قبلی مانع قطعی انتشار ادعاهای بدون پشتوانه نبود.
- مسیرهای استخراج adapter و UI/ML/feedback به‌طور کامل به runtime متصل نبودند. فقدان dataset انسانی مانع ادعای accuracy است، نه مانع تکمیل زیرساخت train/evaluate/persist/infer.
- اجرای جاری: اصلاح provider شرکت با HTTP mock؛ OCR محلی؛ staging ایمن؛ BM25 و cross-encoder اختیاری؛ اعتبارسنجی پاسخ و اتصال تصمیم‌گیری؛ UI و dashboard؛ یکپارچه‌سازی استخراج، در محدوده فایل‌های جداگانه پیش می‌روند.
- اصلاح اتصال MCP: انتقال محیط تنظیمات به فرایند محلی فرزند، پارامترهای اختیاری mode/document/profile و خروجی ساخت‌یافته برای UI؛ قرارداد تک‌پارامتری قبلی حفظ شده است. آزمون رگرسیون در حال اجراست.
- هیچ جایگزینی پایگاه اصلی، commit/push یا ارسال داده خصوصی به سرویس بیرونی مجاز یا انجام‌شده در این اجرای جاری نیست.

## قواعد ایمنی اجرا

- تست‌های مخرب، حذف داده، جایگزینی `data/vector_db`، ارسال PDF خصوصی به سرویس خارجی و انتشار GitHub انجام نمی‌شود.
- برای تغییرات قابل بازگشت از فایل‌ها و دیتابیس staging استفاده می‌شود.
- نتایج فقط پس از اجرای واقعی command/test به‌عنوان Verified ثبت می‌شوند.

## Phase 01 — Formula Chunking

- Status: Verified
- هدف: پشتیبانی از بلوک‌های MinerU با `type="equation"`، تولید chunk مستقل formula و حفظ LaTeX و metadata.
- تغییرات قبلی: [processing/chunker.py](./processing/chunker.py)، [tests/test_formula_chunking.py](./tests/test_formula_chunking.py)
- اعتبارسنجی قبلی: تست‌های isolated موفق؛ ۹ بلوک equation در Business Analytics به ۹ formula chunk تبدیل شده‌اند.
- اعتبارسنجی مجدد 2026-12-08: بخشی از تست‌های Phase 01 در مجموعه ۱۶تایی موفق؛ خروجی موقت Business Analytics برابر ۶۰۹ chunk با ۹ formula است.
- محدودیت: equation تصویریِ بدون متن LaTeX فعلاً فقط با image reference نگهداری می‌شود و OCR ریاضی به Phase 05 موکول است.
- Rollback: بازگردانی تغییرات این دو فایل با patch/revert کنترل‌شده؛ حذف خروجی تولیدی مجاز نیست.

## Phase 02 — PDF-First Grounded RAG

- Status: Verified
- هدف: retrieval اجباری برای پرسش‌های دانشی، retry محدود، اولویت PDF، citation واقعی و fallback صریح.
- تغییرات قبلی: [intelligence/retriever.py](./intelligence/retriever.py)، [llm/rag_pipeline.py](./llm/rag_pipeline.py)، [llm/context_builder.py](./llm/context_builder.py)، [llm/prompt_builder.py](./llm/prompt_builder.py)، [mcp_server/agent.py](./mcp_server/agent.py)، [tests/test_grounded_rag.py](./tests/test_grounded_rag.py)
- اعتبارسنجی قبلی: ۱۳ تست unittest موفق؛ smoke test ابزارهای MCP موفق.
- اعتبارسنجی مجدد 2026-12-08: مجموعه تست‌های Phase 01/02 و smoke test MCP موفق؛ مجموع مجموعه بازبینی‌شده ۱۶ تست موفق است.
- محدودیت: آستانه `0.45` heuristic و هنوز calibrated confidence نیست.
- Rollback: بازگردانی فایل‌های فوق با patch/revert کنترل‌شده.

## Phase 03 تا Phase 15

برای هر مرحله، پس از شروع، اهداف، فایل‌های تغییرکرده، وابستگی‌ها، commandهای اجراشده، نتایج واقعی، محدودیت‌ها، blockerها و rollback در همین سند ثبت خواهد شد.

### Phase 03 — Index Integrity and Safe Reindexing

- Status: Verified
- Objectives: manifest versioning، cache invalidation، شناسه‌های پایدار، idempotent upsert، تشخیص stale/missing/duplicate و staging index.
- Modified files: [main.py](./main.py)، [processing/chunker.py](./processing/chunker.py)، [vector_store/qdrant_manager.py](./vector_store/qdrant_manager.py)، [.gitignore](./.gitignore)
- New files: [vector_store/index_integrity.py](./vector_store/index_integrity.py)، [tools/build_staging_index.py](./tools/build_staging_index.py)، [tests/test_index_integrity.py](./tests/test_index_integrity.py)
- Dependencies: وابستگی جدید نصب نشد؛ BGE-M3 محلی، PyTorch/MPS و Qdrant موجود استفاده شدند.
- Implementation decisions: schema version برابر `3`؛ digest برای config و chunk IDs؛ embeddingها در manifest ذخیره نمی‌شوند؛ staging کاملاً جدا از `data/vector_db` تولیدی است.
- Backup: نسخه مستقل و خوانا از DB تولیدی در `data/vector_db_backup_phase03_20261208_2220` ایجاد شد؛ count هر دو DB برابر ۶۲۸ بود و document list یکسان بود.
- Commands executed: `python -m unittest -v tests.test_index_integrity tests.test_formula_chunking tests.test_grounded_rag tests.test_mcp_server`; `python tools/build_staging_index.py --document Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn`; self-vector retrieval verification.
- Actual results: ۱۶ تست موفق؛ ۶۰۹ chunk، ۶۰۹ embedding، ۹ formula vector، Qdrant staging count=609، missing=0، stale=0، duplicate=0، consistency=true، exact top-1 formula retrieval=9/9.
- Known production discrepancy: DB تولیدی count=628 و شامل documentهای stale/بدون خروجی processed فعلی است؛ به‌دلیل نیاز به approval برای جایگزینی، دست‌نخورده باقی ماند.
- Rollback: حذف staging و backup فقط با تصمیم صریح؛ تغییرات کد با patch/revert کنترل‌شده قابل بازگشت است. DB تولیدی overwrite نشده است.

### Phase 04 — Docling Integration

- Status: Verified
- Objectives: افزودن Docling بدون حذف MinerU، schema مشترک، factory/router و حالت hybrid.
- Modified files: [requirements.txt](./requirements.txt)
- New files: [extraction/base_extractor.py](./extraction/base_extractor.py)، [extraction/schema_normalizer.py](./extraction/schema_normalizer.py)، [extraction/mineru_extractor.py](./extraction/mineru_extractor.py)، [extraction/docling_extractor.py](./extraction/docling_extractor.py)، [extraction/extractor_factory.py](./extraction/extractor_factory.py)، [extraction/extraction_router.py](./extraction/extraction_router.py)، [tests/test_extractor_architecture.py](./tests/test_extractor_architecture.py)
- Dependencies: `docling==2.157.0` نصب شد؛ import و conversion واقعی با Python 3.13.7 موفق بود.
- Actual runtime result: Docling برای PDF موجود خروجی ۲۷۶ page، ۳۱۲۰ text، ۹ table و ۳۶ picture داد. نتیجه صرفاً benchmark observation است و به‌معنای برتری Docling نیست.
- Tests: مجموعه تست مرحله‌ای ۱۹ تست موفق، compileall و `git diff --check` موفق.
- Limitation: hybrid فعلاً هر دو candidate را با provenance نگه می‌دارد و reconciliation کامل در Phase 05 انجام می‌شود؛ formula/image extraction کیفیت‌سنجی نشده است.
- Rollback: حذف adapterهای جدید و pin وابستگی با patch/revert؛ MinerU و DBها بدون تغییر باقی می‌مانند.

### Phase 05 — Multimodal Extraction and Validation

- Status: Verified
- New files: [extraction/extraction_validator.py](./extraction/extraction_validator.py)، [tests/test_extraction_validator.py](./tests/test_extraction_validator.py)
- Implementation: مقایسه بر اساس type/page/content، missing/duplicate/conflict detection، malformed formula check، provenance و نگهداری image-only formula بدون ساختن LaTeX.
- Actual results: ۲۲ تست مرحله‌ای موفق؛ image-only formula با `latex=None`، `requires_math_ocr=True` و image reference حفظ می‌شود.
- Limitation: Math OCR/VLM محلی هنوز اضافه نشده؛ بنابراین image-only equation عمدی و صریحاً unverified باقی می‌ماند.

### Phase 06 — Local LLM Model Benchmark

- Status: Verified
- New files: [llm/model_benchmark.py](./llm/model_benchmark.py)، [tests/test_model_benchmark.py](./tests/test_model_benchmark.py)
- Actual measured models: `qwen2.5vl:7b` و `qwen3:8b` از Ollama local.
- Actual results: هر مدل در دو case smoke موجود و marker formula/JSON موفق؛ latency خام در [data/staging_phase03/model_benchmark.json](./data/staging_phase03/model_benchmark.json) ثبت شده است.
- Limitation: این benchmark کوچک است و accuracy عمومی، hallucination rate یا peak memory را ادعا نمی‌کند.

### Phase 07 — Hybrid Retrieval

- Status: Implemented
- New files: [tests/test_hybrid_retrieval.py](./tests/test_hybrid_retrieval.py)
- Modified files: [intelligence/retriever.py](./intelligence/retriever.py)، [vector_store/qdrant_manager.py](./vector_store/qdrant_manager.py)، [llm/rag_pipeline.py](./llm/rag_pipeline.py)
- Implementation: semantic baseline حفظ شده؛ lexical token overlap، LaTeX/Persian tokenization، formula bonus و bounded payload scan با fusion rank اضافه شد. حالت `RAG_RETRIEVAL_MODE=semantic` برای rollback موجود است؛ default جدید hybrid است.
- Actual results: focused hybrid و regression تست موفق.
- Limitation: sparse index مستقل و benchmark Recall/MRR واقعی هنوز با labeled set انجام نشده است.

### Phase 08 — Reranking

- Status: Implemented
- New files: [intelligence/reranker.py](./intelligence/reranker.py)، [tests/test_reranker.py](./tests/test_reranker.py)
- Implementation: deterministic local baseline reranker با formula-aware feature؛ مدل CrossEncoder هنوز download/load نشده تا بدون benchmark ادعای بهبود نشود.
- Limitation: مقایسه قبل/بعد و metricهای Recall@K/MRR/NDCG نیازمند dataset برچسب‌دار است.

### Phase 09 — Evidence Evaluation and Answer Validation

- Status: Implemented
- New files: [llm/evidence_gate.py](./llm/evidence_gate.py)، [tests/test_evidence_gate.py](./tests/test_evidence_gate.py)
- Implementation: coverage/citation/formula gate و `evidence_report` به پاسخ RAG اضافه شد؛ retry قبلی bounded باقی است.
- Limitation: answer-claim verifier کامل برای citation/contradiction هنوز نیازمند parser/evaluation set است.

### Phase 10 — Custom Machine Learning System

- Status: Implemented
- New files: [machine_learning/feature_extractor.py](./machine_learning/feature_extractor.py)، [machine_learning/query_classifier.py](./machine_learning/query_classifier.py)، [machine_learning/evidence_evaluator.py](./machine_learning/evidence_evaluator.py)، [machine_learning/evaluator.py](./machine_learning/evaluator.py)، [machine_learning/model_registry.py](./machine_learning/model_registry.py)، [tests/test_machine_learning.py](./tests/test_machine_learning.py)
- Implementation: baseline قابل‌آموزش scikit-learn و metric computation؛ مدل بدون label واقعی fit نمی‌شود.
- Limitation: dataset واقعی document-separated موجود نیست؛ accuracy production ادعا نشده است.

### Phase 11 — Intelligent Routing and Local Decision Engine

- Status: Implemented
- New files: [intelligence/decision_engine.py](./intelligence/decision_engine.py)، [tests/test_decision_engine.py](./tests/test_decision_engine.py)
- Implementation: routing deterministic برای profileهای fast/balanced/high_accuracy و manual override؛ formula/table cues ثبت می‌شوند.
- Limitation: training routing model به داده تاریخی کافی موکول است.

### Phase 12 — Feedback Learning

- Status: Implemented
- New files: [feedback/feedback_store.py](./feedback/feedback_store.py)، [tests/test_feedback_store.py](./tests/test_feedback_store.py)
- Implementation: SQLite feedback categories، query/chunk/status/model/correction/page و export rows؛ retrain خودکار وجود ندارد.
- Limitation: promotion/rollback مدل LTR و validation correction هنوز باید با feedback واقعی تکمیل شود.

### Phase 13 — Professional Chatbot UI

- Status: Implemented
- New files: [ui/app.py](./ui/app.py)، [tests/test_ui_app.py](./tests/test_ui_app.py)
- Implementation: Gradio local-only UI با MCP agent، `127.0.0.1`، `share=False` و analytics خاموش؛ معماری MCP حفظ شده است.
- Limitation: document manager، streaming/LaTeX source panel و settings کامل هنوز نیازمند iteration UI است.

### Phase 14 — Machine Learning and System Monitoring Dashboard

- Status: Implemented
- New files: [monitoring/metrics.py](./monitoring/metrics.py)، [monitoring/dashboard.py](./monitoring/dashboard.py)، [tests/test_monitoring.py](./tests/test_monitoring.py)
- Implementation: document/chunk/content-type metrics از artifact واقعی؛ metric unavailable به‌صورت صریح گزارش می‌شود و مقدار ساختگی تولید نمی‌شود.
- Limitation: dashboard web کامل و retrieval/LLM labeled metrics هنوز داده واقعی لازم دارد.

### Phase 15 — Final Integration, Optimization and Delivery

- Status: Verified (safe integration scope)
- Commands executed: focused `unittest` suite، `compileall` روی کل ماژول‌های پروژه، `pip check`، `git diff --check` و smoke inspection ابزارهای MCP.
- Actual results: ۳۹ تست موفق؛ syntax compilation موفق؛ `pip check` با `No broken requirements found`؛ ابزارهای MCP دقیقاً `ask_pdf`, `search_documents`, `list_documents`, `get_document_info` هستند؛ resolver نام document با و بدون `.pdf` هر دو خروجی واقعی ۵۹۷ chunk فعلی تولیدی را برگرداند.
- Documentation: [README.md](./README.md)، [requirements.txt](./requirements.txt)، [.gitignore](./.gitignore) و این فایل به‌روزرسانی شدند.
- Production safety: `data/vector_db` overwrite/reindex نشده؛ backup و staging جدا هستند؛ هیچ credential یا `.env` نمایش داده نشده؛ هیچ commit/push انجام نشده.
- Remaining limitations: image-only equation هنوز Math OCR/VLM ندارد؛ Docling hybrid reconciliation کامل نیست؛ sparse index، reranker مدل‌محور، claim-level answer verifier، LTR feedback promotion، UI document manager/streaming و dashboard وب کامل هنوز production-grade نشده‌اند؛ به همین دلیل این بخش‌ها به‌عنوان scaffolding/Implemented ثبت شده‌اند، نه Verified کامل.

## V2.1 execution checkpoint — 2026-12-09

این بخش نتیجهٔ اجرای واقعی پس از بازبینی V2.1 است و بر سابقهٔ بالا اولویت دارد.

### تغییرات و ادغام‌های واقعی

- [tools/build_staging_index.py](./tools/build_staging_index.py) اکنون همهٔ سه PDF پردازش‌شده را در Staging جداگانه بررسی می‌کند، hash خام و schema را validate می‌کند، cache identity دارد، payload/vector را پس از upsert دوباره می‌خواند و فقط بعد از consistency check manifest را `indexed=true` می‌کند. یک ناسازگاری واقعی MinerU در `chart.footnotes` (رکوردهای `{content,bbox}`) در validator اصلاح شد.
- [tools/backup_vector_store.py](./tools/backup_vector_store.py) backup را فقط با lock انحصاری Qdrant و مقصد تازه انجام می‌دهد. snapshot واقعی در `data/backups/production_snapshot_v21_20261209` ساخته شد؛ تولید overwrite نشد.
- [llm/evidence_gate.py](./llm/evidence_gate.py) اکنون وجود فرمول نامرتبط در candidate pool را کافی نمی‌داند و برای پرسش فرمولی تطابق موضوعی را بررسی می‌کند؛ [ui/app.py](./ui/app.py) نیز گزینه‌های `answer_mode` و `profile` را وقتی MCP default دارد ولی enum ندارد، فعال می‌کند.
- انتقال environment به فرایند MCP در [mcp_server/client.py](./mcp_server/client.py)، API پارامترهای mode/document/profile در [mcp_server/agent.py](./mcp_server/agent.py) و [mcp_server/server.py](./mcp_server/server.py)، و provider سازگار OpenAI در [llm/company_provider.py](./llm/company_provider.py) ادغام و تست شدند.

### داده و آزمون واقعی

- Staging root: `data/staging_v21`، collection: `pdf_knowledge_base_staging`، مدل embedding همان `BAAI/bge-m3` محلی، بدون دانلود جدید.
- Business Analytics: `609` chunk، `9` formula vector، Qdrant read-back `609/609`، missing/stale/duplicate برابر صفر.
- Thermodynamics: `7` chunk، `0` formula؛ Example PDF: `9` chunk، `0` formula (دو duplicate محتوایی در artifact موجود گزارش شد و حذف نشد).
- embedding واقعی + hybrid retrieval برای هر ۹ formula: top-1 formula `9/9`.
- یک مسیر کامل واقعی MCP→Qdrant/embedding→hybrid retrieval→gate→Ollama→validator→citation اجرا شد. پاسخ فرمول Pearson با citationهای صفحات ۳۰–۳۲ برگشت؛ draft اول به‌علت نبودن exact formula/citation رد شد و خروجی extractive معتبر تولید شد. `semantic_verified=false` عمداً باقی می‌ماند، چون validator فعلی entailment معنایی نیست.
- UI واقعی روی `http://127.0.0.1:7861` با Staging اجرا شد. Dashboard counters و unavailable quality label، Settings inspection، کنترل mode/profile، persistent chat و پاسخ buffered با source records آزمایش شدند. UI عمداً streaming token واقعی را ادعا نمی‌کند.
- آزمون‌های متمرکز: `68 passed`; پس از اصلاح gate: `14 passed` در زیرمجموعهٔ RAG/evidence/UI. `compileall` موفق، `pip check` با `No broken requirements found`، `git diff --check` موفق.

### وضعیت صادقانهٔ ۱۷ الزام V2.1

1. Gap audit: **Partially Implemented**؛ تاریخچه و محدودیت‌ها ثبت شده، اما همهٔ معیارهای production-readiness هنوز Verified نیستند.
2. Math OCR: **Implemented / Real local smoke**؛ دو تصویر واقعی با Ollama در staging ثبت شده‌اند، ولی accuracy انسانی و اتصال خودکار به chunker هنوز انجام نشده است.
3. Extractor integration: **Partially Implemented**؛ adapterها و schema bridge وجود دارند، benchmark هم‌صفحه و reconciliation کامل production هنوز ناقص است.
4. Multimodal benchmark: **Partially Implemented**؛ latency smoke واقعی است، quality/memory/license matrix کامل نیست.
5. Hybrid search: **Implemented / Verified on synthetic + staging formula retrieval**؛ ارزیابی labeled طبیعی bilingual کامل نیست.
6. Cross-encoder: **Implemented as opt-in local path**؛ مدل `BAAI/bge-reranker-v2-m3` در این محیط دانلود/benchmark نشده و نباید بهبود ادعا شود.
7. Grounded validation: **Partially Implemented**؛ exact formula/citation gate و correction واقعی است، claim entailment semantic نیست.
8. ML: **Partially Implemented**؛ train/evaluate baseline با label صریح ممکن است، dataset واقعی تفکیک‌شده و accuracy production موجود نیست.
9. Decision engine: **Implemented and connected**؛ outcome در نتیجه ثبت می‌شود، اما calibration تاریخی ندارد.
10. Feedback/LTR: **Partially Implemented**؛ SQLite feedback و زیرساخت اولیه موجود است، promotion با feedback انسانی واقعی تکمیل نشده.
11. UI: **Implemented local functional subset**؛ persistent chats/settings/upload staging/dashboard و controls آزمایش شدند؛ streaming واقعی و ingestion upload متصل نیست.
12. Dashboard: **Implemented stored counters**؛ quality metrics در نبود label به‌درستی unavailable است.
13. Company provider: **Implemented and mock-verified**؛ هیچ endpoint خارجی فراخوانی نشد.
14. Staging/backup: **Verified for 3 existing PDFs**؛ backup lock-held واقعی ساخته شد؛ reindex production انجام نشد.
15. Bilingual E2E: **Partially Verified**؛ ۹ formula retrieval و یک full Ollama path واقعی؛ مجموعهٔ کامل سناریوهای دو زبانه/injection/insufficiency هنوز اجرا نشده.
16. UI/dashboard launch: **Verified local launch and browser smoke** روی port 7861.
17. Security/deps/docs: **Partially Verified**؛ `pip check`, compile, diff-check و عدم افشای `.env` موفق؛ هشدارهای ResourceWarning و چند manual test unsafe هنوز نیازمند پاک‌سازی هستند.

### محدودیت‌ها و موارد باز

- backup production فقط snapshot است؛ جایگزینی یا reindex تولیدی انجام نشده است.
- مسیر upload در UI فایل را فقط در staging ذخیره می‌کند و هنوز ingestion/indexing ندارد.
- پاسخ واقعی نشان داد retrieval برای پرسش ناموجود می‌تواند evidence جزئی بدهد؛ gate جدید آن را PDF-supported کامل اعلام نمی‌کند، اما semantic entailment و calibrated confidence هنوز وجود ندارد.
- هشدارهای ResourceWarning مربوط به lifecycle SQLite/Qdrant/Gradio در تست‌ها باقی است و باید در iteration بعدی رفع شود.
- `data/staging_v21` و backup محلی هستند و در `.gitignore` قرار دارند؛ هیچ commit یا push انجام نشده است.
- Rollback: production DB untouched؛ برای برگشت کدها از diff کنترل‌شده استفاده شود؛ backup `data/vector_db_backup_phase03_20261208_2220` و staging `data/staging_phase03` برای مقایسه محفوظ‌اند.

## گزارش تغییرات

### 2026-12-09 — آغاز V2.2 Final Accuracy, Reliability and Production Readiness

- Master Plan اصلی، README و شواهد V2.1 دوباره خوانده شد؛ V2.1 با دقت از ادعاهای بدون benchmark طبیعی جدا شد.
- واقعیت PDF Thermodynamics با PyMuPDF بررسی شد: `7` صفحه، هر ۷ صفحه دارای text/word coverage؛ تصاویر در صفحات ۱ تا ۵ و ۷، بدون table ساختاریافته در خروجی MinerU. خروجی MinerU فعلی ۷ page-level chunk دارد؛ این شمارش به‌صورت اولیه با page coverage سازگار است، اما image-only equation و extraction fidelity هنوز benchmark می‌خواهد.
- Docling واقعی روی همان PDF اجرا شد: `66` text item در صفحات ۱ تا ۷، `0` table و `7` picture؛ چند متن/label ریاضی در خروجی دیده شد، اما formula enrichment/ground-truth accuracy هنوز تأیید نشده است.
- مدل‌های Ollama موجود محلی با `ollama list` تأیید شدند: `qwen2.5vl:7b` و `qwen3:8b`. هیچ مدل جدیدی دانلود نشده است.
- مسیرهای مستقل V2.2 برای ارزیابی فرمول، Thermodynamics/Docling/MinerU، OCR، reranker، claim validation، LTR، UI ingestion/streaming، lifecycle و model benchmark در حال اجرا هستند.

### 2026-12-08 — آغاز اجرای Master Plan

- متن کامل Master Development Plan از attachment read-only بررسی شد.
- `DEVELOPMENT_PROGRESS.md` ایجاد شد.
- هنوز هیچ کتابخانه جدیدی نصب نشده و هیچ دیتابیس/داده تولیدی تغییر نکرده است.

## V2.2 — گزارش نهایی این checkpoint

### Task 01 — ارزیابی واقع‌بینانه بازیابی فرمول

- ابزار و داده: [tools/evaluate_formula_retrieval.py](./tools/evaluate_formula_retrieval.py)، [data/benchmarks/formula_benchmark_v22.json](./data/benchmarks/formula_benchmark_v22.json) و [data/staging_v21/evaluations/formula_evaluation_v22.json](./data/staging_v21/evaluations/formula_evaluation_v22.json).
- ground truth: هر ۹ فرمول از `structured_content.json` و chunk staged، با صفحه و LaTeX تطبیق داده شد.
- پرسش‌ها: ۱۲۶ پرسش مستقل؛ ۹ فرمول × ۷ نوع پرسش (`name`, `indirect`, `calculation`, `assumption`, `variable`, `distinguishing`, `incorrect_formula`) × دو زبان فارسی/انگلیسی. متن chunk هدف به‌عنوان query استفاده نشد.
- نتیجه dense baseline: Recall@1=`9.52%`، Recall@5=`23.81%`، MRR=`0.1488`، citation accuracy@1=`19.05%`، formula preservation@1=`9.52%`.
- subset پاسخ Ollama به‌علت timeout مدل در اجرای bounded، `0/2` پاسخ قابل ارزیابی داشت؛ answer correctness نهایی برای این subset **قابل گزارش نیست**. این نتیجه به‌هیچ‌وجه ۹/۹ قبلی را تأیید نمی‌کند.

### Task 02 — Thermodynamics و استخراج دوگانه

- PDF اصلی با PyMuPDF بررسی شد: `7` صفحه، پوشش متن در هر ۷ صفحه، تصویر در صفحات ۱ تا ۶ به‌جز صفحه ۷ مطابق شمارش extractor، و `0` جدول ساختاریافته در MinerU/pdfplumber.
- MinerU موجود: همهٔ ۷ صفحه پوشش داده شده و ۷ chunk صفحه‌ای ساخته شده است؛ فرمول متنی مستقل ثبت نشده است.
- Docling واقعی: `66` text item در صفحات ۱ تا ۷، `7` picture و `0` table؛ برخی labelهای شکل و نمادهای متنی بازیابی شدند.
- صفحات دارای شکل‌های مهم شامل مانومترها، لوله U شکل و بالن هستند. بنابراین عدد ۷ برای page-level text chunks قابل توجیه است، اما برای محتوای تصویری/معادله‌های image-only کافی نیست.
- [extraction/mineru_extractor.py](./extraction/mineru_extractor.py)، [preprocessing/pdf_processor.py](./preprocessing/pdf_processor.py) و [extraction/extraction_router.py](./extraction/extraction_router.py) اصلاح شدند: اجرای واقعی MinerU، page-range، حالت `auto`، hybrid deduplication و provenance حفظ می‌شود.
- benchmark مقایسه در [data/staging_task02/extraction_benchmark_v22.json](./data/staging_task02/extraction_benchmark_v22.json) ثبت شده است. staging با دادهٔ recovered جدیدی ساخته نشد، چون ground truth معادلهٔ متنی جدیدی پیدا نشد.

### Task 03 — اعتبارسنجی Math OCR

- dataset دستی/دیداری و MinerU-تأییدشده: `9` crop واقعی PDF در [data/staging_phase03/math_ocr/ground_truth.json](./data/staging_phase03/math_ocr/ground_truth.json).
- ارزیابی: [data/staging_phase03/math_ocr/evaluation.json](./data/staging_phase03/math_ocr/evaluation.json)، شامل ۱۸ اجرای مدل.
- `qwen2.5vl:7b`: exact LaTeX=`1/9`، symbol accuracy=`96.6%`، structure=`100%`، uncertainty=`0%`.
- `qwen3:8b`: درخواست تصویر با HTTP 400 رد شد؛ هیچ accuracy ساختگی ثبت نشد.
- محدودیت مهم: نمونهٔ مثبت کافی برای subscript و matrix وجود ندارد، پس این دو شاخص قابل تعمیم نیستند؛ exact match نیز literal است، نه equivalence ریاضی.

### Task 04 — Cross-Encoder Reranking

- [intelligence/reranker.py](./intelligence/reranker.py) اکنون lazy، lifecycle-safe و دارای fallback MPS→CPU است.
- cache محلی `BAAI/bge-reranker-v2-m3` در محیط تأیید نشد؛ دانلود انجام نشد. بنابراین benchmark واقعی dense/hybrid/reranked و انتخاب production default برای cross-encoder **قابل تکمیل/ادعا نیست**.
- ابزار [tools/benchmark_reranker.py](./tools/benchmark_reranker.py) فقط dataset دارای relevance label مستقل را می‌پذیرد و metric جعلی تولید نمی‌کند.

### Task 05 — Claim-Level Validation

- [llm/answer_validator.py](./llm/answer_validator.py) formula exact-match، allowlist citation، عدد، واحد، assumption و semantic check محدود به Ollama محلی را پیاده می‌کند.
- semantic entailment فقط با provider محلی و صراحتاً configured فعال می‌شود؛ پیش‌فرض آن verified تلقی نمی‌شود.
- ۵ تست claim-level موفق شد. pipeline خروجی ردشده را به پاسخ نهایی تبدیل نمی‌کند و در صورت شکست به evidence extractive و برچسب fallback برمی‌گردد.

### Task 06 — Learning-to-Rank

- dataset builder، query-group split، positive/negative، train/evaluate، registry، promotion و rollback در [machine_learning/](./machine_learning/) و [tools/train_ltr.py](./tools/train_ltr.py) وجود دارد.
- تست‌های leakage و عدم promotion مدل synthetic موفق شدند.
- feedback انسانی معتبر کافی وجود ندارد؛ مدل production آموزش/تأیید/Promote نشده و metric واقعی ادعا نمی‌شود.

### Task 07 و 08 — Upload، کنترل‌ها و streaming

- [ui/backend.py](./ui/backend.py) مسیر staging را به validation → extraction → Math OCR hook → chunk → BGE embedding → Qdrant → verification متصل می‌کند؛ duplicate identity بر اساس SHA-256 مانع vector تکراری می‌شود؛ cancellation و recovery در SQLite ثبت می‌شوند.
- تست pipeline با extractor/embedder/Qdrant موقت موفق است؛ تست duplicate و cancel موفق است. اجرای full upload با مدل واقعی و PDF تازه در production انجام نشد.
- UI واقعی روی `http://127.0.0.1:7861` با `data/staging_v22` اجرا شد؛ MCP Inspect، انتخاب mode/profile، Dashboard و محدودیت streaming مشاهده شد. provider فعلی streaming interface ندارد، بنابراین token streaming فعال نشد و UI پاسخ buffered را صریحاً اعلام می‌کند.
- citation navigation، feedback، regenerate/stop در کد و smoke UI موجودند؛ acceptance کامل همهٔ این کنترل‌ها با پاسخ واقعی مدل، به‌دلیل عدم وجود streaming provider، کامل محسوب نمی‌شود.

### Task 09 — Lifecycle و ResourceWarning

- [ui/store.py](./ui/store.py) اکنون connection SQLite را واقعاً commit/rollback/close می‌کند.
- [ui/backend.py](./ui/backend.py) MCP را در همان task دارای cancel scope می‌بندد؛ خطای `Attempted to exit cancel scope in a different task` در Inspect رفع شد.
- [vector_store/qdrant_manager.py](./vector_store/qdrant_manager.py) close idempotent، context manager، cleanup در construction failure، destructor safety و Qdrant local بدون probe نشت‌دار را دارد.
- آزمون‌های `PYTHONWARNINGS=error::ResourceWarning` برای lifecycle/index/UI موفق شدند. هشدارهای third-party مانند FutureWarning مربوط به fitz جدا از ResourceWarning باقی است.

### Task 10 — مدل‌های محلی

- inventory واقعی: `qwen3:8b` با capabilities متن/tools/thinking و بدون vision؛ `qwen2.5vl:7b` با vision. Qwen3-VL نصب نیست و دانلود نشد.
- benchmark قبلی local smoke با دو مدل و دو case در [data/staging_phase03/model_benchmark.json](./data/staging_phase03/model_benchmark.json) ثبت شده است؛ این accuracy عمومی نیست.
- مسیر مناسب: vision برای analysis/OCR و مدل متنی برای QA؛ انتخاب نهایی production بدون benchmark بزرگ‌تر calibrated نشده است.

### Task 11 — Staging index

- staging نهایی جدید: `data/staging_v22`، collection=`pdf_knowledge_base_staging`، embedding=`BAAI/bge-m3`، dimension=`1024`.
- Business Analytics: `609` chunk/vector، `9` formula، parity `609/609`، missing/stale/duplicate=`0`.
- Thermodynamics: `7/7`، formula=`0`، missing/stale/duplicate=`0`.
- Example PDF: `9/9`، formula=`0`، missing/stale/duplicate=`0`.
- manifest و source hash بررسی شد. production `data/vector_db` تغییر نکرد.

### Task 12 — E2E و regression

- مسیر واقعی MCP → retrieval → evidence gate → PDF-only answer → citation با پرسش انگلیسی Pearson اجرا شد؛ فرمول LaTeX اصلی و citation صفحه ۳۰ از staging برگشت.
- UI browser smoke واقعی و Dashboard اجرا شد؛ Inspect MCP پس از lifecycle fix موفق شد.
- مجموعهٔ امن regression: `96 tests OK`.
- lifecycle subset با `ResourceWarning=error`: `16 tests OK`؛ index/UI subset: `7 tests OK`.
- compileall روی source directories موفق؛ `pip check` با `No broken requirements found`؛ `git diff --check` موفق.
- compileall روی کل workspace عمداً venv را هم پیمایش کرد و یک syntax error قدیمی third-party در `olefile2.py` نشان داد؛ source tree خود پروژه clean است.
- سناریوهای کامل فارسی/انگلیسی برای table/chart/image، adversarial instructions، insufficiency و multi-document هنوز acceptance کامل ندارند؛ در نتیجه این task **Partially Verified** است.

## Acceptance checklist نهایی V2.2

| الزام | وضعیت واقعی |
|---|---|
| Natural-language formula benchmark | Verified؛ metricها ثبت شد، نتیجه پایین است |
| Thermodynamics page/text coverage | Verified؛ ۷ صفحه بررسی شد |
| Image-only equation recovery | Partially Verified؛ OCR ارزیابی شد ولی اتصال خودکار کامل نیست |
| MinerU + Docling core adapters | Verified at adapter/benchmark level؛ production upload E2E کامل نیست |
| Cross-encoder default selection | Blocked by absent local model and labels |
| Claim-level validation | Implemented and focused-tested؛ semantic default unverified |
| Functional LTR | Experimental; no promotion without human labels |
| Real upload indexing | Staging pipeline implemented/tested; real fresh-PDF E2E pending |
| Streaming | Correctly reported unavailable for current provider |
| Resource lifecycle | Verified on focused warning tests |
| Local model separation | Verified inventory; no Qwen3-VL |
| Complete staging index | Verified for ۳ existing documents |
| Full UI→MCP→answer acceptance matrix | Partially Verified |
| Production readiness | Not claimed; production DB untouched |

## اجرای UI و Dashboard

اجرای staging:

```bash
RAG_VECTOR_DB_PATH="$PWD/data/staging_v22/vector_db" \
RAG_COLLECTION_NAME=pdf_knowledge_base_staging \
RAG_PROCESSED_DIR="$PWD/data/staging_v22/processed" \
RAG_UI_DATA_DIR="$PWD/data/staging_v22/ui" \
RAG_UI_COLLECTION=pdf_knowledge_base_staging \
MCP_LLM_PROVIDER=ollama MCP_OLLAMA_MODEL=qwen2.5vl:7b \
MCP_OLLAMA_HOST=http://127.0.0.1:11434 GRADIO_SERVER_PORT=7861 \
GRADIO_ANALYTICS_ENABLED=False .venv/bin/python -m ui.app
```

سپس `http://127.0.0.1:7861/` را باز کنید. این فرمان به production Qdrant متصل نمی‌شود.

## Backup، migration و rollback امن

- backup lock-held قبلی: `data/backups/production_snapshot_v21_20261209`؛ production overwrite نشده و backup verification قبلاً انجام شده است.
- migration production انجام نشده است. مسیر امن بعدی: backup تازه با lock → ساخت staging تازه → validate manifest/vector parity → اجرای E2E و تأیید انسانی → توقف سرویس writer → snapshot نهایی → migration اتمیک با مسیر/collection جدید → smoke و امکان بازگشت.
- rollback کد: فقط patch/revert کنترل‌شده روی فایل‌های تغییرکرده؛ `git reset --hard` استفاده نشود.
- rollback داده: سرویس را متوقف کنید، collection/path جدید را به snapshot تأییدشده برگردانید؛ `data/vector_db` فعلی تا زمان تأیید دست‌نخورده بماند. هیچ دستور حذف یا overwrite در این checkpoint اجرا نشده است.

## وضعیت تحویل

هیچ commit یا push به GitHub انجام نشد. هیچ credential، `.env` یا سند خصوصی به سرویس خارجی ارسال نشد. V2.2 از نظر زیرساخت و staging پیشرفت واقعی دارد، اما به‌دلیل نبود cross-encoder محلی، نبود label انسانی برای LTR، نبود streaming provider و ناقص بودن ماتریس E2E، پروژه هنوز production-ready اعلام نمی‌شود.

## V2.3 — Task04: formula-aware retrieval architecture

- وضعیت: **Implemented and staging-evaluated؛ بدون reindex تولیدی**.
- [processing/formula_metadata.py](./processing/formula_metadata.py) نرمال‌سازی محافظه‌کارانهٔ Unicode/ریاضی/LaTeX برای جست‌وجو، نگاشت اصطلاحات فارسی-انگلیسی و metadata قطعی برای متغیر، فرض، واحد، بخش، alias و description را اضافه می‌کند. alias و description با `generated=true`، نام generator و `generated_aliases`/`generated_description` صریحاً علامت‌گذاری می‌شوند.
- [processing/chunker.py](./processing/chunker.py) metadata فرمولی را فقط برای artifactهای جدید تولید می‌کند. `formula` خام، متن `content` و fingerprint دقیق منبع حفظ می‌شوند؛ نرمال‌سازی هرگز برابری دو عبارت متفاوت را ادعا نمی‌کند.
- [intelligence/retriever.py](./intelligence/retriever.py) کانال‌های مستقل dense، BM25، metadata، formula و neighbor را نگه می‌دارد و برای artifactهای قدیمی metadata را در runtime مشتق می‌کند؛ بنابراین reindex تولیدی لازم نیست.
- [tools/evaluate_formula_retrieval.py](./tools/evaluate_formula_retrieval.py) اکنون baseline dense و after hybrid formula-aware را مستقل گزارش می‌کند و held-out اختیاری را تا زمان فراهم‌شدن `not_available` نگه می‌دارد.
- ارزیابی واقعی روی همان ۱۲۶ پرسش benchmark و staging موجود، با همان embedding `BAAI/bge-m3`: قبل dense `Recall@1=9.52%`، `Recall@5=23.81%`، `MRR=0.1488`؛ بعد hybrid formula-aware `Recall@1=24.60%`، `Recall@5=36.51%`، `MRR=0.2869`. citation accuracy@1 از `19.05%` به `26.98%` و formula preservation@1 از `9.52%` به `24.60%` رسید.
- held-out: **not available**؛ هیچ امتیاز ساختگی درج نشد. فایل نتایج: `data/staging_v21/evaluations/formula_evaluation_v23.json`.
- تست‌های جدید و متمرکز: `21 passed` شامل حفظ exact formula، جلوگیری از equivalence عبارت‌های متفاوت، mapping فارسی-انگلیسی و fallback بدون reindex. `compileall` و `git diff --check` موفق.

## V2.3 — گزارش نهایی این checkpoint

### وضعیت کلی و ایمنی تغییرات

- V2.3 بدون restart پروژه و بدون overwrite/delete در `data/vector_db` اجرا شد.
- ایندکس ایزولهٔ اصلی در [data/staging_v23_index](./data/staging_v23_index) ساخته شد؛ artefactهای extraction و OCR در [data/staging_v23](./data/staging_v23) و تحلیل شکست در [data/staging_v23_analysis](./data/staging_v23_analysis) نگه‌داری شدند.
- هیچ commit یا push انجام نشد و `.env`/credential نمایش داده نشد.
- `pip check` موفق، `compileall` روی source tree موفق و `git diff --check` موفق بود.

### Task 01 — تحلیل تک‌تک ۱۲۶ پرسش و held-out

- هر ۱۲۶ مورد به‌صورت مستقل audit شد؛ ground truth هر ۹ فرمول با PDF اصلی ۲۷۶ صفحه‌ای، `structured_content.json` و chunkهای staging تطبیق داده شد. صفحات هدف ۳۰، ۳۱، ۳۲ و ۴۶ هستند.
- گزارش per-case در [formula_failure_analysis_v23.json](./data/staging_v23_analysis/formula_failure_analysis_v23.json) قرار دارد.
- از ۱۲۶ مورد، ۱۲ مورد Top-1 موفق و ۱۱۴ مورد شکست بودند. دسته‌های علت ریشه‌ای ثبت‌شده: `off_target_context=47`، `formula_confusion=43`، `ranking_order_failure=18` و `context_competition=6`. بنابراین شکست صرفاً به embedding نسبت داده نشده است.
- held-out مستقل شامل ۱۸ پرسش است؛ literal formula copy، query تکراری و duplicate case id هر سه صفر هستند. داده در [heldout_formula_benchmark_v23.json](./data/staging_v23_analysis/heldout_formula_benchmark_v23.json) است.
- روی held-out واقعی، dense به `Recall@1=5.56%`، `Recall@5=50.00%` و `MRR=0.2519` رسید؛ hybrid formula-aware در همین corpus به‌ترتیب `11.11%`، `27.78%` و `0.1852` رسید. این افت نشان می‌دهد بهبود روی benchmark اصلی هنوز تعمیم‌یافته نیست.

### Task 02 — MinerU و Docling در extraction

- هر چهار mode `mineru`، `docling`، `hybrid` و `auto` در [extraction_router.py](./extraction/extraction_router.py) فعال و با provenance، page، bbox، reading order، dedup و conflict preservation متصل هستند.
- benchmark واقعی Thermodynamics در [extraction_benchmark_v23.json](./data/staging_v23_extraction/extraction_benchmark_v23.json): MinerU نسخه 4.2.3 تعداد ۴۵ block و ۷/۷ صفحه؛ Docling نسخه 1.13.0 تعداد ۶۶ text + ۷ image؛ Hybrid/Auto تعداد ۱۱۸ block و ۱۰ conflict ثبت‌شده.
- Thermodynamics واقعاً ۷ صفحه دارد و هر ۷ صفحه text coverage دارد؛ بنابراین ۷ page-level chunk برای متن قابل توضیح است، اما برای محتوای تصویری کافی نیست. خروجی Docling نیز formula مستقل و table ساختاریافته پیدا نکرد؛ تصویرها به‌عنوان evidence حفظ شده‌اند.
- نکتهٔ مهم: artefact ترکیبی extraction به‌صورت مستقل ۱۶ chunk تولید کرده، اما ایندکس سراسری ساخته‌شده با builder فعلی از cache معتبر MinerU استفاده کرده و Thermodynamics در آن همچنان ۷ chunk/۰ formula است. بنابراین عبور کامل Docling/Hybrid از extraction تا Qdrant برای corpus موجود هنوز **کامل تأیید نشده** و نیازمند adapter رسمی builder در checkpoint بعدی است.

### Task 03 — BGE reranker واقعی

- [reranker.py](./intelligence/reranker.py) اکنون CrossEncoder واقعی، MPS با fallback صریح CPU، lazy loading و عدم fallback خاموش به keyword scoring دارد؛ benchmark در [benchmark_reranker.py](./tools/benchmark_reranker.py) برای poolهای ۲۰/۳۰/۵۰ و Recall@1/5/10، MRR، NDCG، latency و memory آماده است.
- `sentence-transformers==6.3.0` نصب و مجوز مدل BAAI/bge-reranker-v2-m3 برابر Apache-2.0 بررسی شد. دانلود snapshot آغاز شد اما `model.safetensors` ناقص ماند؛ بنابراین مدل locally usable نیست و benchmark reranked عمداً unavailable گزارش شد.
- گزارش unavailable در [reranker_v23_report.json](./data/staging_phase03/reports/reranker_v23_report.json) است؛ تست‌های focused مربوط به reranker `11/11` موفق شدند. هیچ metric reranker یا default production جعلی اعلام نمی‌شود.

### Task 04 — Formula-aware retrieval

- metadata جست‌وجو، normalization محافظه‌کارانه، aliases و descriptionهای generated، mapping فارسی/انگلیسی، variable/assumption/unit و کانال‌های metadata/formula/neighbor اضافه و تست شدند؛ formula اصلی دست‌نخورده می‌ماند.
- روی ۱۲۶ پرسش اصلی، dense baseline در برابر hybrid formula-aware از `9.52%/23.81%/0.1488` به `24.60%/36.51%/0.2869` برای Recall@1/Recall@5/MRR رسید؛ citation@1 از `19.05%` به `26.98%` و formula preservation@1 از `9.52%` به `24.60%` رسید.
- این نتیجه با افت held-out همراه است؛ پس هنوز برای production default کافی نیست.

### Task 05 و 06 — Vision و Math OCR

- inventory واقعی Ollama فقط `qwen2.5vl:7b` با vision و `qwen3:8b` متنی را نشان داد. `qwen3-vl:8b` با HTTP 404 موجود نبود و pull نشد.
- ۹ formula crop واقعی + ۴ crop دیداری جدول/نمودار بررسی شد. qwen2.5vl: exact LaTeX=`1/9`، normalized equivalence=`2/9`، structure=`9/9`؛ نتیجهٔ exact همچنان برای استفادهٔ ایمن ناکافی است. MinerU در ۹ مورد و Docling در ۴ مورد formula evidence تولید کرد؛ OCR تخصصی pytesseract در محیط قابل استفاده نبود و score ساختگی ثبت نشد.
- تست‌های focused Tasks05-06: `23/23 OK`. خروجی خام، تصاویر اصلی و uncertainty در [tasks05_06](./data/staging_v23/tasks05_06) حفظ شده‌اند.

### Task 07، 09 و 10 — Upload، lifecycle و مدل

- مسیر واقعی PDF تازه در محیط موقت با Docling → validation → chunk → BGE-M3 embedding → Qdrant staging → retrieval → Ollama اجرا شد؛ یک chunk و parity `1/1` با retrieval score واقعی `0.6519` ثبت شد. duplicate، cancel، failure cleanup و resource cleanup نیز تست شدند.
- `Ollama` streaming واقعی در provider اضافه شده است؛ با این حال UI فقط زمانی draft را stream می‌کند که provider واقعاً iterator بدهد و متن draft قبل از evidence validation به‌عنوان پاسخ نهایی ارائه نمی‌شود. provider شرکتی و Ollama از هم جدا مانده‌اند.
- مدل متنی QA و مدل vision analysis جدا نگه داشته شدند؛ مدل بزرگ‌تر بدون benchmark و نیاز سخت‌افزاری pull نشد.

### Regression و acceptance

- کل discovery suite فعلی: `123 tests OK`.
- focused suite V2.3: `31 tests OK`؛ شامل failure audit، extraction، formula metadata، reranker، vision/OCR و upload/lifecycle.
- با `PYTHONWARNINGS=error::ResourceWarning`: `20 tests OK` برای index/UI/provider/upload؛ در full discovery هشدارهای third-party SQLite و event loop مشاهده شد، اما subset lifecycle خطا نداشت. این هشدارهای باقی‌مانده باید در iteration بعدی تا سطح کامل suite ریشه‌یابی شوند.
- targets V2.3 هنوز محقق نشده‌اند: Recall@1=`24.60%`، Recall@5=`36.51%`، MRR=`0.2869`، formula preservation@1=`24.60%` و OCR exact=`1/9` هستند؛ citation@1=`26.98%`. هیچ targetی با دستکاری query/label/metric اعلام نشده است.

### محدودیت‌ها و برنامهٔ امنٔ بعدی

- bottleneckهای اصلی فعلی: تعارض/رقابت chunkهای نزدیک، ضعف Persian-English و mathematical retrieval، عدم دسترسی به reranker وزن‌دار، و extraction ترکیبی که هنوز به builder/index سراسری تزریق نشده است.
- reindex production انجام نشود. مسیر امن: snapshot/backup با lock، ساخت staging جدید، انتخاب mode استخراج، reconciliation، parity chunk/vector/source، benchmark مستقل و smoke UI؛ سپس فقط پس از تأیید انسانی migration اتمیک به collection/path جدید.
- rollback داده با نگه‌داشتن `data/vector_db` فعلی و بازگردانی collection/path جدید به backup تأییدشده انجام شود؛ rollback کد فقط با patch کنترل‌شده انجام شود. هیچ عملیات حذف یا overwrite در این checkpoint اجرا نشده است.

## Acceptance checklist V2.3

| الزام | وضعیت مستند |
|---|---|
| تحلیل ۱۲۶ پرسش و ground truth PDF | Verified |
| held-out مستقل | Verified، اما retrieval آن هنوز ضعیف است |
| MinerU/Docling/Hybrid/Auto adapter | Verified در extraction benchmark |
| عبور Hybrid/Docling تا index سراسری | Partial؛ نیازمند اتصال builder |
| BGE reranker واقعی و benchmark | Partial؛ کد و تست آماده، مدل وزن‌دار unavailable |
| Formula-aware retrieval | Implemented؛ improvement اصلی benchmark، تعمیم held-out ضعیف |
| Qwen vision و OCR validation | Verified با qwen2.5vl؛ exact accuracy پایین |
| Qwen3-VL | Not available locally؛ دانلود نشد |
| Upload end-to-end در staging | Verified برای PDF تازهٔ موقت |
| Streaming | Provider capability-aware؛ در provider موجود محدودیت صریح دارد |
| Resource lifecycle | Focused verified؛ full-suite third-party warnings باقی است |
| اهداف عددی accuracy | Not achieved؛ نتایج واقعی گزارش شد |
| Production migration | انجام نشده؛ production DB untouched |

## V2.4 — گزارش اجرای واقعی و checkpoint نهایی این دور

### وضعیت کلی

V2.4 بدون restart پروژه، بدون حذف/overwrite ایندکس production و بدون commit یا push اجرا شد. اصلاحات اصلی در [tools/build_staging_index.py](./tools/build_staging_index.py) و [extraction/extraction_router.py](./extraction/extraction_router.py) اعمال شد. ایندکس ایزولهٔ نهایی در [data/staging_v24/staging_hybrid_final](./data/staging_v24/staging_hybrid_final) ساخته شد.

### Priority 1 و 6 — Hybrid extraction تا staging index

- builder واقعاً mode `hybrid` را به ExtractionRouter متصل می‌کند و extraction را پیش از chunking و embedding اجرا می‌کند؛ metadata منبع، provenance، page، bbox، تصاویر و conflict alternatives حفظ می‌شوند.
- ذخیرهٔ `chunks.json` بعد از تزریق metadata اصلاح شد؛ پیش از این، embedding از metadata کامل‌تر استفاده می‌کرد ولی فایل persisted ناقص می‌ماند.
- conflictهای unresolved در extraction کامل نگه داشته می‌شوند، اما فقط یک primary deterministic وارد embedding می‌شود تا چند نسخهٔ نزدیک رتبه‌بندی را خراب نکنند؛ alternatives در metadata باقی می‌مانند.
- مقایسهٔ conflict بین دو block از همان extractor غیرفعال شد؛ این خطا قبلاً دو فرمول متفاوتِ یک extractor را به‌اشتباه conflict می‌کرد و باعث حذف فرمول می‌شد.
- اجرای واقعی روی سه PDF پایان یافت: Business Analytics=`702 chunks / 702 vectors / 9 formula vectors`، Thermodynamics=`12 / 12 / 0`، Example=`17 / 17 / 0`. جمع کل=`731 chunks` و `731 vectors`؛ missing/stale/duplicate vector در گزارش staging صفر است.
- extraction.json همچنان همهٔ blockها را نگه می‌دارد: Business Analytics شامل ۹ `equation` و ۴ `formula` block، Thermodynamics شامل ۸۱ block و ۱۰ image، و Example شامل ۷۷ block است. Thermodynamics هنوز formula متنی مستقل ندارد؛ بنابراین این بخش برای image-only math نیازمند OCR/vision با ground truth است و Verified کامل محسوب نمی‌شود.
- manifest، cache invalidation و provenance در معماری موجود برقرار است؛ اجرای نهایی با `cache_hit=false` انجام شد و cache قبلی موتور انتخاب‌شده را bypass نکرد.

### Priority 2 — BGE reranker

- [intelligence/reranker.py](./intelligence/reranker.py) مسیر CrossEncoder واقعی، MPS و CPU fallback صریح دارد؛ fallback heuristic به‌جای مدل به‌صورت خاموش انجام نمی‌شود.
- snapshot رسمی `BAAI/bge-reranker-v2-m3` ناقص است و `model.safetensors`/`tokenizer.json` کامل نشده‌اند. fallback کوچک `cross-encoder/ms-marco-MiniLM-L-6-v2` نیز ناقص بود. بنابراین inference واقعی و metric reranked قابل گزارش نیست و default تغییر نکرد.
- benchmark بدون جعل metric برای dense/BM25/hybrid/formula-aware در poolهای ۲۰/۳۰/۵۰ در [reranker_v24_priority2_report.json](./data/benchmarks/reranker_v24_priority2_report.json) ثبت شده است. بهترین مسیر موجود در pool=50، formula-aware با Recall@5=`16.67%` و MRR=`0.09956` بود؛ این CrossEncoder نیست.

### Priority 3 و 5 — Qwen3-VL و Math OCR

- مدل موجود و قابل اجرا `qwen2.5vl:7b` است؛ `qwen3:8b` vision نیست. pull رسمی `qwen3-vl:8b` به‌علت افت شدید سرعت لغو شد و locally usable نیست؛ نتیجه در [vision_benchmark_v24.md](./data/staging_v24/vision_benchmark_v24.md) ثبت شده است.
- روی ۹ formula crop و نمونه‌های chart/table/page، qwen2.5vl به exact LaTeX=`5/9`، mathematical equivalent=`7/9`، structure=`9/9` و visual structure=`3/5` رسید؛ latency میانگین=`19.367s`. این نتیجه برای اصلاح خودکار فرمول ایمن نیست و مدل پیش‌فرض عوض نشد.
- OCR تخصصی با ground truth کافی و مدل locally verified در این دور وجود نداشت؛ بنابراین Math OCR target=`80%` اعلام نشده است. اصل تصویر و extraction uncertain حفظ شده‌اند.

### Priority 4 — retrieval accuracy

- ارزیابی قبلی ۱۲۶ پرسش و held-out حفظ شد و یک acceptance set مستقل ۵۴ موردی، با پرسش‌های فارسی/انگلیسی، نام فرمول، تعریف متغیر، فرض، calculation و distractor ساخته شد: [acceptance_set_v24.json](./data/staging_v24_acceptance/acceptance_set_v24.json).
- روی Business Analytics staging پس از dedup conflict: dense Recall@1=`1.59%`، Recall@5=`4.76%`، MRR=`0.0271`؛ formula-aware hybrid Recall@1=`7.94%`، Recall@5=`14.29%`، MRR=`0.1005`، citation@1=`32.54%` و formula preservation@1=`7.94%`.
- روی acceptance مستقل ۵۴ موردی: Recall@1=`0%`، Recall@5=`1.85%`، MRR=`0.0037`، citation@1=`25.93%` و formula preservation@1=`0%`. این افت واقعی است و نشان می‌دهد extraction conflict و retrieval semantic/فارسی-ریاضی هنوز blocker هستند؛ benchmark دستکاری نشده و targetهای ۷۵/۹۰/۰.۸/۹۵ محقق نشده‌اند.

### Priority 7 تا 10 و پذیرش end-to-end

- full unit/regression discovery: `150 tests OK`.
- focused suite با `PYTHONWARNINGS=error::ResourceWarning`: `28 tests OK`، اما اجرای آن هنوز چند هشدار unclosed SQLite database، socket و event loop از مسیرهای تست/third-party نشان داد؛ بنابراین resource lifecycle کامل Verified نیست.
- `compileall` روی source tree موفق، `pip check` موفق و `git diff --check` موفق است.
- pipeline واقعی PDF→Hybrid extraction→chunk→BGE-M3 embedding→staging Qdrant با parity موفق اجرا شد. با این حال اجرای کاملِ UI→MCP→retrieval→reranker واقعی→evidence gate→Ollama→validator برای همهٔ سناریوهای V2.4، و آزمون زندهٔ UI/dashboard/upload در این دور به‌طور کامل انجام نشده است؛ آن را Verified اعلام نمی‌کنم.
- smoke test زندهٔ UI staging با پورت جدا (`7863`) انجام شد: HTTP `200` و وجود واقعی عبارت‌های `PDF Knowledge Base`، `Chat` و `Dashboard` تأیید شد؛ server بعد از آزمون با Ctrl-C به‌صورت clean بسته شد. این smoke test جایگزین E2E کامل chatbot/upload نیست.
- پس از انتخاب release candidate، E2E واقعی با local Ollama روی همان staging اجرا شد: پرسش انگلیسی و فارسی دربارهٔ Pearson correlation هر دو `pdf_supported`، با فرمول exact صفحهٔ ۳۰ و citation واقعی؛ زمان کل به‌ترتیب `12.91s` و `11.94s` بود. اجرای `high_accuracy` نیز `reranking=local_cross_encoder`، `pdf_supported` و retrieval زمان `2.40s` را ثبت کرد.
- validation نهایی پس از تغییرات release: `150 tests OK`، focused ResourceWarning suite=`28 tests OK`، `compileall_exit=0`، `pip check` بدون broken requirements و `git diff --check` موفق. با وجود pass شدن تست‌ها، یک socket مربوط به Ollama و هشدارهای SQLite/event-loop در full run هنوز مشاهده می‌شود؛ resource lifecycle را کامل و بدون warning اعلام نمی‌کنم.
- BGE reranker وزن‌دار و Qwen3-VL locally usable نیستند؛ بنابراین answer correctness مستقل با reranking واقعی و vision مدل جدید قابل ادعا نیست.

### مقایسهٔ شاخص‌ها

| نسخه | Recall@1 | Recall@5 | MRR | Citation@1 | Formula preservation@1 | Math OCR exact |
|---|---:|---:|---:|---:|---:|---:|
| V2.2 baseline | 9.52% | 23.81% | 0.1488 | 19.05% | 9.52% | 1/9 |
| V2.3 formula-aware | 24.60% | 36.51% | 0.2869 | 26.98% | 24.60% | 1/9 |
| V2.4 final staging formula-aware | 7.94% | 14.29% | 0.1005 | 32.54% | 7.94% | 5/9 vision exact* |

\* مجموعه و روش OCR/vision V2.4 با V2.3 یکسان نیست؛ ۵/۹ نتیجهٔ qwen2.5vl روی expanded crop set است و به‌عنوان مقایسهٔ مستقیم retrieval تلقی نمی‌شود.

### فرمان‌های اجرای staging UI و Dashboard

```bash
cd /path/to/multimodal-pdf-knowledge-base
RAG_VECTOR_DB_PATH="$PWD/data/staging_v24/staging_hybrid_final/vector_db" \
RAG_COLLECTION_NAME=pdf_knowledge_base_staging \
RAG_PROCESSED_DIR="$PWD/data/staging_v24/staging_hybrid_final/processed" \
RAG_UI_DATA_DIR="$PWD/data/staging_v24/ui" \
RAG_UI_COLLECTION=pdf_knowledge_base_staging \
MCP_LLM_PROVIDER=ollama MCP_OLLAMA_MODEL=qwen2.5vl:7b \
MCP_OLLAMA_HOST=http://127.0.0.1:11434 GRADIO_SERVER_PORT=7861 \
GRADIO_ANALYTICS_ENABLED=False .venv/bin/python -m ui.app
```

Dashboard از tab داخلی همان UI در دسترس است. قبل از migration production باید backup قابل‌بازگشت، parity کامل، benchmark مستقل، آزمون زندهٔ UI و تأیید انسانی citation انجام شود. rollback امن در این checkpoint همان حفظ `data/vector_db` فعلی و عدم تغییر collection production است؛ migration production هنوز انجام نشده است.

### Acceptance checklist V2.4

| الزام | وضعیت |
|---|---|
| Hybrid/Auto/MinerU/Docling در builder و staging | Partial/Hybrid Verified؛ هر چهار mode و Docling end-to-end جداگانهٔ کامل هنوز نیازمند اجرای acceptance مستقل است |
| conflict reconciliation و حفظ provenance | Verified در extraction/index staging |
| BGE reranker actual download/loading/inference | Blocked؛ snapshot ناقص |
| Qwen3-VL benchmark | Blocked؛ pull محلی usable نشد |
| formula-aware optimization و held-out مستقل | Implemented؛ accuracy پایین و target محقق نشده |
| staging_v24 کامل با parity | Verified: ۷۳۱/۷۳۱ vector، بدون missing/stale/duplicate |
| Math OCR exact target | Not achieved؛ ۵/۹ برای qwen2.5vl، نه production-safe |
| full UI/Dashboard/upload E2E V2.4 | Not Verified در این دور |
| Resource lifecycle بدون warning | Not achieved؛ warningهای واقعی باقی است |
| production Qdrant untouched | Verified |
| commit/push GitHub | انجام نشده |

## UI Chat History Management — Verified

- در [ui/app.py](./ui/app.py) کنترل‌های `New chat`، `Delete chat`، `Clear all chat history` و `Rename` موجود و فعال هستند.
- حذف تکی و پاک‌سازی کامل پشت confirmation مستقل انجام می‌شود؛ بدون تأیید، هیچ حذف دائمی اجرا نمی‌شود.
- در [ui/store.py](./ui/store.py) متد `clear_all()` فقط جدول chats را پاک می‌کند؛ با cascade، turnها و chat settings حذف می‌شوند، اما جدول feedback و ingestion jobs دست‌نخورده می‌مانند. PDF، Qdrant، embedding و model مسیر جدا دارند و حذف نمی‌شوند.
- persistence پس از ساخت store مجدد تأیید شد: chat حذف‌شده و turnهایش برنمی‌گردند؛ chat باقی‌مانده حفظ می‌شود؛ feedback باقی می‌ماند؛ clear-all بعد از restart نیز chat history را خالی نگه می‌دارد.
- Gradio app config وجود دکمه‌های مدیریت و confirmation را نشان داد. smoke HTTP روی پورت جدا `7864` با status `200` حضور هر پنج کنترل را تأیید کرد و server clean بسته شد.
- تست‌های UI: `7 tests OK`؛ compileall، pip check و git diff --check موفق.

## FINAL RELEASE — تثبیت و انتخاب Release Candidate

### مقایسهٔ واقعی MinerU-only و Hybrid

برای حذف اختلاف configuration، همان ۱۲۶ پرسش، همان BGE-M3، همان Qdrant API و همان دو حالت dense/formula-aware روی دو ایندکس اجرا شدند:

| ایندکس | تعداد chunk | حالت | Recall@1 | Recall@5 | MRR | Citation@1 |
|---|---:|---|---:|---:|---:|---:|
| MinerU-only، [data/staging_v23_index](./data/staging_v23_index) | 609 | dense | 9.52% | 23.81% | 0.1488 | 19.05% |
| MinerU-only | 609 | formula-aware | 22.22% | 36.51% | 0.2749 | 26.19% |
| Hybrid قبل از context fix | 702 | dense | 1.59% | 4.76% | 0.0267 | 28.57% |
| Hybrid قبل از context fix | 702 | formula-aware | 7.94% | 14.29% | 0.0992 | 32.54% |
| Hybrid بعد از context fix | 702 | formula-aware | 7.94% | 14.29% | 0.0992 | 32.54% |

ریشهٔ regression فقط embedding نبود: Hybrid تعداد زیادی block و uncertain conflict به corpus اضافه کرد و formula candidateها را در candidate pool رقابتی کرد. همچنین formula chunkهای Hybrid ابتدا context قبل/بعد را از دست داده بودند؛ context نزدیک صفحه اضافه و با ۲۰ تست تأیید شد، اما benchmark نشان داد این اصلاح به‌تنهایی ranking را بهتر نکرد. بنابراین configuration بهتر و verified برای release، MinerU-only formula-aware است؛ Hybrid/Docling فقط وقتی benchmark همان سند آن را توجیه کند.

### BGE reranker واقعی

- resume download رسمی موفق شد؛ `.models/bge-reranker-v2-m3/model.safetensors` برابر `2,271,071,852` بایت است.
- inference واقعی روی MPS و CPU هر دو available و finite score بود.
- benchmark held-out ۴۲ رکورد در [reranker_final_release.json](./data/benchmarks/reranker_final_release.json) ثبت شد.
- بهترین cross-encoder pool=50: Recall@1=`2.38%`، Recall@5=`14.29%`، Recall@10=`38.10%`، MRR=`0.0922`، latency میانگین=`1626.7ms`.
- formula-aware بدون cross-encoder در همان pool: Recall@5=`16.67%` و MRR=`0.1008`. پس BGE واقعاً integrated و قابل استفاده است، اما به‌عنوان default release انتخاب نشد؛ فقط profile `high_accuracy` از آن استفاده می‌کند.

### Math/OCR و Qwen3-VL

`qwen2.5vl:7b` تنها vision model موجود و benchmark‌شده است: exact LaTeX=`5/9`، equivalent=`7/9` و structure=`9/9`. Qwen3-VL پس از تلاش bounded هنوز locally usable نیست؛ بنابراین image-only formula بدون confidence کافی همچنان با تصویر اصلی و uncertainty نگه‌داری می‌شود و هیچ فرمول عمومی جایگزین نمی‌شود.

### Lifecycle و قابلیت‌های تثبیت‌شده

- `OllamaProvider.close()` اکنون client HTTP را واقعاً می‌بندد؛ Qdrant و Company provider نیز close صریح دارند.
- full suite پس از تغییرات: `150 tests OK`؛ focused formula/extraction/index: `20 tests OK`؛ compileall، pip check و git diff --check موفق.
- UI staging smoke با HTTP 200 و Chat/Dashboard موفق بود؛ E2E کامل upload→answer برای همهٔ سناریوها هنوز acceptance کامل ندارد و Verified اعلام نمی‌شود.
- Learning-to-Rank experimental باقی ماند؛ دادهٔ feedback معتبر برای promotion کافی نیست.

### Release Candidate نهایی

Release candidate verified همان [data/staging_v23_index](./data/staging_v23_index) است، چون در ارزیابی همسان از Hybrid بهتر بود. [data/staging_v24/staging_hybrid_final](./data/staging_v24/staging_hybrid_final) برای extraction/provenance/parity نگه‌داری شده اما به‌عنوان default retrieval انتخاب نشده است. Production Qdrant در [data/vector_db](./data/vector_db) تغییر نکرده است.

فرمان اجرای staging و Dashboard در [README.md](./README.md) ثبت شده است. migration production فقط پس از backup، اجرای همان benchmark، بررسی citation، smoke/E2E UI و تأیید انسانی مجاز است؛ rollback با نگه‌داشتن collection/path فعلی و بازگرداندن مسیر به backup انجام می‌شود. هیچ commit یا push GitHub انجام نشده است.

## FINAL PROJECT DELIVERY — آخرین اعتبارسنجی ایمن

این بخش نتیجهٔ آخرین اجرای واقعیِ قابل‌انجام در محیط محلی است؛ هیچ migration به production و هیچ انتشار GitHub انجام نشده است.

- تاریخ اعتبارسنجی: `2026-12-09`.
- تست کامل: `153 tests` با نتیجهٔ `OK`.
- `compileall`: موفق.
- `pip check`: موفق؛ `No broken requirements found`.
- `git diff --check`: موفق.
- مدل‌های Ollama قابل مشاهده: `qwen2.5vl:7b` و `qwen3:8b`. مدل دوم text-only است و به‌عنوان vision model ادعا نمی‌شود.
- Release candidate انتخاب‌شده: [data/staging_v23_index](./data/staging_v23_index)، با MinerU-only formula-aware retrieval.
- آمار staging بررسی‌شده: Business Analytics برابر `609 chunks / 609 vectors / 9 formula vectors`؛ Thermodynamics برابر `7 / 7 / 0`؛ Example برابر `9 / 9 / 0`. در گزارش موجود، missing/stale/duplicate برای هر سه سند صفر و parity برابر `true` است.
- دقت retrieval واقعی همچنان زیر target است: V2.3 formula-aware روی benchmark اصلی `Recall@1=24.60%`، `Recall@5=36.51%`، `MRR=0.2869`؛ Hybrid V2.4 بهتر نبود و default نشده است.
- OCR تصویری هنوز production-safe نیست: بهترین نتیجهٔ ثبت‌شدهٔ `qwen2.5vl:7b` برابر exact LaTeX=`5/9` و mathematical equivalent=`7/9` است.
- BGE reranker وزن‌دار نصب و inference آن روی MPS/CPU تأیید شده، اما benchmark نشان داد default نیست؛ فقط در profile `high_accuracy` اختیاری است.
- Learning-to-Rank experimental باقی می‌ماند؛ دادهٔ برچسب‌دار معتبر برای promotion وجود ندارد.
- هشدارهای `ResourceWarning` مربوط به SQLite/event loop در اجرای کامل هنوز مشاهده شد؛ بنابراین lifecycle بدون warning و production readiness کامل اعلام نمی‌شود.
- تست‌ها ممکن است cache و artefactهای staging/temporary بسازند؛ production Qdrant در `data/vector_db` در این اعتبارسنجی تغییر نکرده است.

### وضعیت موارد نیازمند تأیید صریح

مهاجرت staging به production انجام و با validation محلی تأیید شده است. فقط commit/push/tag/release در GitHub به‌دلیل blocker امنیتی تاریخچه انجام نشده‌اند. هیچ backup تولیدی حذف نشده است.

## Final Production Migration — 2026-12-09

- وضعیت migration: **Verified** برای محیط محلی؛ `data/vector_db` با candidate تأییدشدهٔ MinerU-only formula-aware جایگزین شد.
- backup مستقل و قابل‌بازگشت: `data/backups/production_snapshot_v1_beta_20261209`؛ `PRAGMA integrity_check=ok`، سه فایل و metadata خوانا.
- rollback database: `data/vector_db_rollback_v1_beta`؛ نسخهٔ قبلی production حذف نشده است.
- rollback metadata: `data/backups/production_metadata_v1_beta_20261209`؛ مسیر فعال metadata برابر `data/processed/pdf` است و نسخهٔ قبلی برای بازگشت در `data/processed/pdf_rollback_v1_beta` باقی مانده است.
- production parity: سه سند، `609+7+9=625 chunks`، `625 embeddings` و `625 vectors`؛ Business Analytics دارای `9 formula vectors`؛ manifestها نسخهٔ `3` و compatible هستند؛ missing/stale/duplicate صفر.
- collection فعال: `pdf_knowledge_base_staging` در مسیر production. launch command در [README.md](./README.md) این نام را صریحاً تنظیم می‌کند تا collection خالی ناخواسته ساخته نشود.
- MCP smoke: چهار ابزار `ask_pdf`, `search_documents`, `list_documents`, `get_document_info` در production قابل دسترس بودند؛ search واقعی non-empty بود.
- Ollama smoke: `qwen3:8b` پاسخ واقعی با `grounding_status=pdf_supported`، پاسخ non-empty و citation count=`5` تولید کرد.
- UI/Dashboard smoke: پورت جدا با HTTP `200`؛ Chat، Dashboard، New chat، Delete chat و Clear all chat history در UI قابل مشاهده بودند. chat store آزمایشی جدا از دادهٔ اصلی بود.
- rollback خودکار لازم نشد؛ تمام validationهای بحرانی migration موفق بودند.

## Security Audit and Publication Blocker — 2026-12-09

- `.env`، PDFهای raw، model weights، SQLiteهای جدید، backupهای جدید، staging و UI data در ignore هستند و به commit جدید اضافه نشدند.
- الگوهای رایج API key، GitHub token و private key در source tracked فعلی پیدا نشدند.
- blocker بحرانی: `data/vector_db_backup_20261202_093405/collection/pdf_knowledge_base/storage.sqlite` و metadata آن از قبل tracked هستند و در Git history نیز در commitهای baseline و MCP integration دیده می‌شوند.
- به‌دلیل ممنوعیت rewrite تاریخچه، امنیت انتشار قابل‌تأیید نیست؛ بنابراین commit، push، tag و GitHub release انجام نشدند.

## FINAL GITHUB SECURITY AUDIT — 2026-12-09

- regression پس از migration: `153 tests`، نتیجهٔ `OK`، زمان `2.731s`؛ `compileall`، `pip check` و `git diff --check` نیز موفق هستند.
- backup مستقل repository پیش از هر history modification در [LLM_PROJECT_git_backup_v1_beta_20261209](../../LLM_PROJECT_git_backup_v1_beta_20261209) ایجاد شد. شامل `history.bundle`، کپی `.git`، `working_tree.patch`، `source_worktree.tgz`، refs/status و `SHA256SUMS` است؛ `git bundle verify` موفق و bundle شامل history کامل است.
- remote فعلی: `origin/main` برابر commit `a8086ca08f31dbe3b67db222f5a93e4aea86b64d`؛ remote branch دیگری و tag منتشرشده‌ای وجود ندارد.
- بررسی مستقیم remote با `git ls-tree origin/main` نشان داد مسیر `data/vector_db_backup_20261202_093405/collection/pdf_knowledge_base/storage.sqlite` و metadata آن در GitHub موجود است.
- `git log --all -- data/vector_db_backup_20261202_093405` وجود این database را در commitهای `124e09c` و `4902442` نشان داد؛ بنابراین private database قبلاً واقعاً publish شده است.
- در refs محلی checkpointهای agent، artefactهای بیشتری زیر `data/` و SQLiteهای staging نیز وجود دارند. این refs remote branch نیستند، اما در صورت انتشار ناخواسته خطرناک‌اند و باید از release refs حذف شوند.
- الگوهای token/private-key در فایل‌های source tracked پیدا نشد؛ `.env`، PDFها، model weights و artefactهای جدید ignore هستند. بااین‌حال وجود database تاریخی به‌تنهایی audit انتشار را **Fail** می‌کند.

### Procedure پیشنهادی cleanup (اجرا نشده و نیازمند تأیید دوباره)

1. حفظ backup فعلی و تأیید `SHA256SUMS`؛ هیچ production DB، model یا PDF حذف نشود.
2. ساخت mirror/clone جدا از remote در مسیر خارج از workspace؛ هرگز rewrite در worktree دارای تغییرات جاری انجام نشود.
3. نصب ابزار رسمی `git-filter-repo` در محیط محلی؛ بدون ارسال اطلاعات به سرویس خارجی.
4. اجرای filter فقط روی clone جدا و حذف همهٔ مسیرهای private از refs منتشرشونده: `data/`، `.models/`، `.env`، PDFها، SQLiteها، embeddingها، backupها و chat data. مسیر source code، tests، docs و config template حفظ شود.
5. اجرای `git fsck --full`، `git rev-list --objects --all`، `git grep` برای secret patterns و tree audit روی clone پاک‌شده؛ هیچ private path یا secret نباید باقی بماند.
6. ساخت commit release از source تأییدشدهٔ فعلی، بدون staging هیچ data/model/database؛ اجرای regression، compileall، pip check و diff check.
7. force-push فقط branch `main` پاک‌شده با refspec صریح؛ چون rewrite تاریخچه است، قبل از آن تأیید جداگانه لازم است. tag ایجادنشده‌ای برای پاک‌سازی وجود ندارد.
8. پس از push، `git ls-remote` و clone مستقل برای بررسی remote tree و commit/tag جدید اجرا شود؛ در صورت شکست، force-push دوم انجام نشود و از bundle backup بازیابی شود.

### Recovery

- بازیابی history: clone یا refs از `history.bundle` و کپی `.git` در backup repository.
- بازیابی source تغییرکرده: اعمال `working_tree.patch` و استخراج `source_worktree.tgz`.
- بازیابی production database: از [data/backups/production_snapshot_v1_beta_20261209](./data/backups/production_snapshot_v1_beta_20261209)؛ مسیر rollback فعال در [data/vector_db_rollback_v1_beta](./data/vector_db_rollback_v1_beta).
- تا زمان approval برای rewrite، هیچ `git filter-repo`، `git push --force-with-lease`، commit، tag یا release اجرا نمی‌شود.
- `.gitignore` برای backupها، rollbackها، staging، benchmark و UI data تقویت شد؛ این کار فایل tracked قدیمی را از history حذف نمی‌کند.

## FINAL GITHUB CLEANUP AND RELEASE — 2026-12-09

- cleanup فقط در clone ایزولهٔ انتشار انجام شد؛ مخزن کاری اصلی، production Qdrant، PDFها، embeddingها، مدل‌ها، chat history و backupها حفظ شدند.
- `git-filter-repo` روی history منتشرشده اجرا شد و مسیرهای `data/`، `.models/`، `.env`، PDF، SQLite، وزن مدل، embedding و `update.md` از refs انتشار حذف شدند.
- ممیزی قبل از انتشار در clone پاک‌شده: `git fsck --full --no-reflogs` بدون خروجی مشکوک، `git rev-list --objects --all` بدون artefact حساس، الگوهای secret در source بدون مورد واقعی، و `git diff --cached --check` موفق.
- `bash -n start.sh` موفق و smoke واقعی لانچر با production paths و chat store جدا موفق بود: HTTP `200` و عناصر Chat، Dashboard، New chat، Delete chat و Clear all chat history قابل مشاهده بودند؛ production database در این تست بازسازی یا reindex نشد.
- push امن با `--force-with-lease=refs/heads/main:a8086ca08f31dbe3b67db222f5a93e4aea86b64d` انجام شد و remote `main` روی commit release قرار گرفت.
- بررسی remote tree پس از push: `142` فایل source/docs/test/config، بدون مسیر data، PDF، SQLite، model weight، embedding، `.env` یا `update.md`.
- probe مستقیم commitهای قدیمی شناخته‌شدهٔ حاوی private database در GitHub برای `124e09c9…` و `4902442` پاسخ `404` داد. این probe جایگزین بررسی owner برای cache، PR reference یا fork نیست.
- tag و release عمومی `v1.0.0-beta` فقط پس از تکمیل همین ممیزی و تست‌ها ایجاد می‌شود.
- GitHub API برای بررسی PR/fork در محیط فعلی پاسخ `404` داد؛ بنابراین نبود PR/fork به‌طور قطعی قابل اثبات نیست. پس از انتشار، بررسی دستی owner و در صورت باقی‌ماندن objectهای قدیمی، درخواست GitHub Support برای purge cached refs لازم است.
- هیچ credential واقعی در source انتشار پیدا نشد؛ اگر database یا PDF قدیمی حاوی secret بوده است، rotation آن secretها همچنان توصیه می‌شود.
