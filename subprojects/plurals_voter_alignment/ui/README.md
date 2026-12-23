# Voter Alignment UI

Self-contained React/TypeScript UI for the Plurals Voter Alignment flow.
The only Studio wiring is the `5. Voter Alignment` nav entry in `App.tsx`,
the Tailwind `@source` line in `frontend/src/index.css`, and the module
resolution mappings in `frontend/tsconfig.json` / `frontend/vite.config.ts`.

## Layout

- `api.ts` — typed client for `/api/v1/voter-alignment/*`, stage labels,
  answer masking helpers and localStorage key constants.
- `components/SpeakerSearchPanel.tsx` — politician select (`leaders.yaml`),
  semantic query / topic / keyword filters, selectable chunk cards with
  expandable Greek text and **Generate Questionnaire**.
- `components/JobProgressBanner.tsx` — `job_id`, status, current Plurals
  stage timeline and elapsed timer (polling resumes after reload).
- `components/QuestionnaireView.tsx` /
  `components/QuestionnaireCard.tsx` — scrollable closed-question cards with
  `YES / NO / NEUTRAL / SKIP / UNSUPPORTED`, salience and claim-category
  badges, `q_pos` / `q_neg` phrasing toggle, optional rationale and a
  collapsed *See source context* drawer.
- `components/AlignmentDashboard.tsx` — `A_idx`, same-sign agreement,
  coverage/skip rate, MAE_w, polarity-flip metrics, side-by-side
  User vs. Politician breakdown with verbatim evidence and a collapsed
  excluded-rhetorical-items panel.
- `pages/VoterAlignmentPage.tsx` — orchestrates search → async job →
  questionnaire → alignment, persisting the active `job_id` in
  `localStorage` and polling every 6 s.
