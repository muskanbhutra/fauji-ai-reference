# Tests

Run everything from the `Fauji_LLM` folder (with the venv active).

| What | Command | Needs |
|---|---|---|
| Solver endpoint + router logic | `python tests/test_skills_api.py` | no model, no GPU |
| Plan-in-chat prompt builder | `python tests/test_plan_chat.py` | no model, no GPU |
| Aircraft library + its endpoints | `python tests/test_aircraft_specs.py` | no model, no GPU |
| Questions about attached aircraft | `python tests/test_aircraft_chat.py` (add `--live` for 14 questions to the running server) | no model; `--live` needs the server |
| Routing accuracy, patrol and aircraft (real model) | `python tests/test_routing.py` | chatbot server running, `FAUJI_LLM_API_KEY` set |
| Plan questions (real model) | `python tests/test_plan_chat.py --live` | chatbot server running, `FAUJI_LLM_API_KEY` set |
| Sign-in check on the server (Google tokens, old key, middleware) | `python tests/test_auth.py` | fastapi, httpx, google-auth, cachecontrol, requests, cryptography; no internet |
| Feedback endpoints: vote with skill label, thumbs-down details record | `python tests/test_feedback_log.py` | fastapi, httpx, google-auth; no internet |
| Redesigned page: sign-in, chat, feedback (simulated server and Google) | `NODE_PATH=<folder with node_modules/jsdom> node tests/test_chatbot_v4_page.js` | node + jsdom 24 |
| PWA files and service worker rules | `node tests/test_pwa.js` | node |
| Page behaviour in a browser | `bash tests/e2e/run_e2e.sh` | playwright + Chrome, fake model (stub server) |

The two real-model tests are evaluation sets: keep their questions out of any training data.
The browser tests build a copy of the page in `tests/e2e/_work/` (safe to delete) and never touch the real site.
