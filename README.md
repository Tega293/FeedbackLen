# FeedbackLens

FeedbackLens is a React and Tailwind CSS customer-feedback analyzer backed by a Python NLP API. Pandas and NumPy handle tabular data; spaCy handles English tokenization and lemmatization; scikit-learn provides TF-IDF and three classical models. Optional Gensim Word2Vec is available. Plotly draws interactive web charts, while Python Matplotlib and WordCloud create the review word cloud. Results export to CSV, and SQLite stores accounts and saved history. Optional features include Pidgin-aware preprocessing, DistilBERT fine-tuning, suggested replies, sign-in with saved history, and a Render deployment blueprint.

## Run it locally

You need Python 3.10+, Node.js 18+, and npm.

### Start the API (terminal 1)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m uvicorn api:app --reload --port 8000
```

### Start the React website (terminal 2)

```powershell
npm install
npm run dev
```

Open the Vite address, usually `http://localhost:5173`. The API documentation is at `http://localhost:8000/docs`. Set `VITE_API_URL` if the API runs at another address.

## Train and analyze

Training CSV needs `review`, `sentiment`, and `topic` columns.

| Column | Allowed values |
|---|---|
| `review` | Non-empty review text |
| `sentiment` | `Positive`, `Negative`, `Neutral` |
| `topic` | `Delivery`, `Price`, `Product Quality`, `Customer Service`, `Payment` |

The data templates in `data/` have headers only. Add permitted reviews and human-checked labels. Keep the brief's 200 local evaluation reviews separate from training. Remove personal information and check the source platform's terms before collecting, storing or sharing reviews.

For a Kaggle Datafiniti product reviews CSV with `reviews.text` and `reviews.rating` columns, prepare a smaller labeling file with pandas and NumPy:

```powershell
python prepare_kaggle_data.py .\1429_1.csv .\data\reviews_to_label.csv --sample-size 1000
```

Ratings 1–2 map to Negative, 3 to Neutral, and 4–5 to Positive. The script leaves `topic` blank because a star rating cannot reliably say whether the review is about delivery, price, product quality, customer service, or payment. Fill in those topic labels by hand before training.

Upload the labeled CSV in the training panel, choose English or Nigerian English & Pidgin processing, then choose TF-IDF or optional Word2Vec features. spaCy tokenizes and lemmatizes text. The app compares Logistic Regression, Naive Bayes, and Linear SVM on a stratified holdout where the data is large enough. Matplotlib and WordCloud render a word cloud; Plotly draws the interactive dashboard charts. The final models are saved in `data/` so they survive local API restarts. Predictions include sentiment, topic, and a suggested reply for negative reviews. The reply is a general, editable draft; review it before using it.

Word2Vec is optional. Install its extra package before selecting it:

```powershell
python -m pip install -r requirements-word2vec.txt
```

Analysis results can be exported as CSV. SQLite stores account, session, and saved-history data in `data/feedbacklens.sqlite3`. Plotly is loaded from its pinned CDN script in `index.html`, so the browser needs internet access to render the interactive charts.

## Optional extras

### Nigerian Pidgin and code-mixed reviews

Select **Nigerian English & Pidgin** before training. spaCy still provides tokenization and lemmatization; this mode avoids English stop-word deletion and normalizes a small, visible list of common Pidgin spellings. It is a lightweight starter, not a full Pidgin/Yoruba/Igbo/Hausa language model. For reliable local-language results, collect and label examples in the language varieties your business receives, then evaluate them separately.

### DistilBERT comparison

The default requirements keep the main app small. To install the optional transformer packages:

```powershell
python -m pip install -r requirements-transformers.txt
```

Train the classical models first, keep the labeled CSV selected, then open **Model health** and start DistilBERT fine-tuning. It uses the same stratified holdout rule as the classical sentiment comparison. Training runs in the API background, usually takes minutes on CPU, and saves its model in `data/transformer_model/`. It needs the pretrained model files from Hugging Face the first time it runs. A GPU is helpful but not required. This DistilBERT model is English-focused; the Pidgin setting applies to the classical models.

### Accounts and saved history

New accounts need a username, email, and password of at least 12 characters. FeedbackLens emails a six-digit confirmation code that expires after 10 minutes; it allows five attempts and rate-limits resends to one per minute. The account is created only after the code is confirmed. Passwords and confirmation codes are stored as salted scrypt hashes; session tokens are random, stored hashed in SQLite, and sent in HttpOnly cookies. Analysis is not saved automatically: sign in and choose **Save history**. You can delete individual saved reviews. The local database is `data/feedbacklens.sqlite3` (ignored by Git). Avoid saving identifiable customer text unless you have permission and a clear need.

### Configure confirmation email

The API sends confirmation codes through an SMTP provider. Set these environment variables in the same terminal/environment used to start the API, then restart it:

| Variable | Example/value |
|---|---|
| `SMTP_HOST` | Your email provider's SMTP server |
| `SMTP_PORT` | `587` for STARTTLS or `465` for SSL |
| `SMTP_SECURITY` | `starttls` for port 587 or `ssl` for port 465 |
| `SMTP_USERNAME` | SMTP login name (if required) |
| `SMTP_PASSWORD` | SMTP password or provider API key (if required) |
| `SMTP_FROM_EMAIL` | Sender address verified with your provider |
| `SMTP_FROM_NAME` | `FeedbackLens` |

The Render Blueprint defines these as service environment variables; set the SMTP credentials there without committing them to Git. For better inbox placement, use a transactional email provider and authenticate the sender domain with the provider's SPF and DKIM DNS records, and publish a DMARC policy. No app can guarantee that a recipient's email provider will never place a message in spam. During development, check the spam folder; if SMTP is not configured, sign-up shows a setup error instead of silently creating an unverified account.

For a public deployment, set `COOKIE_SECURE=true`, `REQUIRE_ACCOUNT_FOR_TRAINING=true`, and the exact website origin in `ALLOWED_ORIGINS`. The included Render Blueprint does this and attaches persistent storage. SQLite on a Render disk supports one API instance; use a managed database and shared model storage if scaling to multiple instances.

## Git and GitHub

The project directory is ready to track with Git. From PowerShell, review changes and commit them:

```powershell
git status
git add .
git commit -m "Build FeedbackLens customer feedback analyzer"
```

To use GitHub, create an empty repository in your GitHub account, then connect and push it (replace the address with your repository's URL):

```powershell
git remote add origin https://github.com/YOUR-USERNAME/FeedbackLens.git
git branch -M main
git push -u origin main
```

The local project currently has no GitHub remote configured. Keep private review data, SQLite files, model files, and passwords out of commits; `.gitignore` excludes the generated database and model files.

## Deploy on Render

`render.yaml` defines the React static site and Python API. Push this repository to a Git host, connect it to Render as a Blueprint, and review the services before creating them. The Blueprint prompts for `ALLOWED_ORIGINS`; enter the HTTPS origin of the deployed static site (for example, `https://your-site.onrender.com`, with no trailing slash). The frontend's API URL is wired to the API hostname. The API service uses a persistent disk for accounts, history, and saved models.

The blueprint selects a 1 CPU / 2 GB API plan and a persistent disk. Render requires a paid web-service plan for persistent disks, and the transformer dependencies are intentionally excluded from the default deployment. If you want to fine-tune DistilBERT online, update the API build command to install `requirements-transformers.txt` and confirm the service has enough memory and disk space first. The blueprint prepares the app for deployment; it does not publish it or create a Render account.

## Project files

- `src/FeedbackLens.jsx`, `src/styles.css` — responsive React UI, dashboard, account forms and saved-history view.
- `api.py` — FastAPI API for training, prediction, accounts and history.
- `src/feedback_lens.py` — classical models, language-aware cleaning and reply drafts.
- `src/visualization.py` — Matplotlib and WordCloud image generation.
- `prepare_kaggle_data.py` — pandas/NumPy helper for preparing a Kaggle CSV for manual topic labeling.
- `src/transformer_model.py` — optional DistilBERT fine-tuning and prediction.
- `src/storage.py` — SQLite account/session/history storage.
- `render.yaml` — Render frontend/API deployment setup.
- `requirements-transformers.txt` — optional PyTorch and Transformers dependencies.
- `requirements-word2vec.txt` — optional Gensim Word2Vec dependency.
- `notebooks/feedbacklens_workflow.ipynb` — data exploration and evaluation notebook.
- `report/PROJECT_REPORT.md` — project report outline.

This starter has not collected the required datasets or measured project scores. Record the results you actually obtain; the brief's targets are goals, not guaranteed outcomes.
#   F e e d b a c k L e n  
 