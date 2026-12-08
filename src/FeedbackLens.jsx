import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity, ArrowDownToLine, ArrowRight, BarChart3, BrainCircuit, Check, ChevronDown,
  CircleHelp, Clock3, CloudUpload, Copy, FileText, Gauge, LayoutDashboard, LoaderCircle, LogIn, LogOut, Menu,
  MessageSquareText, Search, ShieldCheck, Sparkles, ThumbsDown, ThumbsUp, Trash2, Upload, X,
} from 'lucide-react'

const API_SETTING = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const API = /^https?:\/\//i.test(API_SETTING) ? API_SETTING : `https://${API_SETTING}`
const sentimentColors = { Positive: '#69dfb5', Neutral: '#93a5c6', Negative: '#ff7b8c' }
const topicColors = ['#5eead4', '#9c8cff', '#ffb969', '#73a9ff', '#fb86b7']

function cx(...values) { return values.filter(Boolean).join(' ') }
function downloadCsv(rows) {
  const quote = (value) => `"${String(value ?? '').replaceAll('"', '""')}"`
  const fields = ['review', 'sentiment', 'topic']
  if (rows.some(row => row.transformer_sentiment)) fields.push('transformer_sentiment')
  if (rows.some(row => row.suggested_reply)) fields.push('suggested_reply')
  const content = [fields.join(','), ...rows.map(row => fields.map(field => quote(row[field])).join(','))].join('\r\n')
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob(['\ufeff', content], { type: 'text/csv;charset=utf-8' }))
  link.download = 'feedbacklens_results.csv'
  link.click()
  URL.revokeObjectURL(link.href)
}
function parseCsv(text) {
  const rows = []
  let row = [], cell = '', quoted = false
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]
    if (quoted && ch === '"' && text[i + 1] === '"') { cell += '"'; i += 1 }
    else if (ch === '"') quoted = !quoted
    else if (ch === ',' && !quoted) { row.push(cell); cell = '' }
    else if ((ch === '\n' || ch === '\r') && !quoted) {
      if (ch === '\r' && text[i + 1] === '\n') i += 1
      row.push(cell); rows.push(row); row = []; cell = ''
    } else cell += ch
  }
  if (cell.length || row.length) { row.push(cell); rows.push(row) }
  const headers = (rows.shift() || []).map(value => value.trim().replace(/^\ufeff/, '').toLowerCase())
  const index = headers.indexOf('review')
  if (index < 0) throw new Error("The CSV needs a column named 'review'.")
  return rows.map(item => item[index]).filter(value => value?.trim())
}

function GlassCard({ children, className = '' }) {
  return <section className={cx('glass-card', className)}>{children}</section>
}
function SectionTitle({ icon: Icon, title, detail, action }) {
  return <div className="section-title"><div className="section-icon"><Icon size={17} /></div><div><h2>{title}</h2>{detail && <p>{detail}</p>}</div>{action}</div>
}
function SentimentPill({ value }) {
  const Icon = value === 'Positive' ? ThumbsUp : value === 'Negative' ? ThumbsDown : Activity
  return <span className={cx('sentiment-pill', value?.toLowerCase())}><Icon size={13} />{value}</span>
}
function MetricCard({ label, value, note, icon: Icon, color }) {
  return <GlassCard className="metric-card"><div className="metric-top"><span>{label}</span><span className="metric-icon" style={{ color, background: `${color}18` }}><Icon size={17} /></span></div><div className="metric-value">{value}</div><div className="metric-note">{note}</div></GlassCard>
}

export default function FeedbackLens() {
  const [status, setStatus] = useState({ trained: false, training_rows: 0, metrics: {} })
  const [metrics, setMetrics] = useState({})
  const [keywords, setKeywords] = useState({})
  const [results, setResults] = useState([])
  const [wordcloudImage, setWordcloudImage] = useState(null)
  const [review, setReview] = useState('')
  const [file, setFile] = useState(null)
  const [trainingFile, setTrainingFile] = useState(null)
  const [busy, setBusy] = useState('')
  const [notice, setNotice] = useState(null)
  const [tab, setTab] = useState('overview')
  const [menuOpen, setMenuOpen] = useState(false)
  const [keywordTopic, setKeywordTopic] = useState('Delivery')
  const [selectedLanguage, setSelectedLanguage] = useState('english')
  const [selectedFeature, setSelectedFeature] = useState('tfidf')
  const [selectedModel, setSelectedModel] = useState('Logistic Regression')
  const [account, setAccount] = useState(null)
  const [authOpen, setAuthOpen] = useState(false)
  const [authMode, setAuthMode] = useState('login')
  const [authStage, setAuthStage] = useState('credentials')
  const [authUsername, setAuthUsername] = useState('')
  const [authEmail, setAuthEmail] = useState('')
  const [authPassword, setAuthPassword] = useState('')
  const [verificationCode, setVerificationCode] = useState('')
  const [authBusy, setAuthBusy] = useState(false)
  const [historyRows, setHistoryRows] = useState([])
  const inputRef = useRef(null)
  const trainRef = useRef(null)
  const languageInitialized = useRef(false)

  const refreshStatus = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/status`, { credentials: 'include' })
      const data = await response.json()
      if (response.ok) {
        setStatus(data); setMetrics(data.metrics || {})
        if (!languageInitialized.current) {
          setSelectedLanguage(data.language || 'english')
          setSelectedFeature(data.feature_method || 'tfidf')
          languageInitialized.current = true
        }
      }
    } catch { /* Server may not be running yet. */ }
  }, [])
  useEffect(() => { refreshStatus() }, [refreshStatus])
  useEffect(() => { if (notice) { const timer = setTimeout(() => setNotice(null), 4500); return () => clearTimeout(timer) } }, [notice])
  useEffect(() => {
    fetch(`${API}/api/auth/me`, { credentials: 'include' }).then(response => response.json()).then(data => {
      if (data.signed_in) setAccount({ username: data.username })
    }).catch(() => {})
  }, [])
  useEffect(() => {
    if (!account) { setHistoryRows([]); return }
    fetch(`${API}/api/history`, { credentials: 'include' }).then(response => response.ok ? response.json() : Promise.reject()).then(data => setHistoryRows(data.rows || [])).catch(() => {})
  }, [account])
  useEffect(() => {
    if (status.transformer_job?.state !== 'training') return undefined
    const timer = setInterval(refreshStatus, 2500)
    return () => clearInterval(timer)
  }, [status.transformer_job?.state, refreshStatus])
  useEffect(() => {
    if (!menuOpen) return undefined
    const closeOnEscape = (event) => { if (event.key === 'Escape') setMenuOpen(false) }
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [menuOpen])

  const train = async () => {
    if (!trainingFile) return setNotice({ kind: 'error', text: 'Choose your labelled training CSV first.' })
    setBusy('train')
    try {
      const body = new FormData(); body.append('file', trainingFile); body.append('selected_language', selectedLanguage); body.append('selected_feature', selectedFeature)
      const response = await fetch(`${API}/api/train`, { method: 'POST', body, credentials: 'include' })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Training did not complete.')
      setStatus(data); setMetrics(data.metrics || {}); setKeywords(data.keywords || {}); setSelectedLanguage(data.language || selectedLanguage); setSelectedFeature(data.feature_method || selectedFeature)
      setKeywordTopic(Object.keys(data.keywords || {})[0] || 'Delivery')
      setNotice({ kind: 'success', text: `Models ready. Trained on ${data.training_rows.toLocaleString()} labelled reviews.` })
    } catch (error) { setNotice({ kind: 'error', text: error.message || 'Could not reach the API. Is the Python server running?' }) }
    finally { setBusy('') }
  }

  const runAnalysis = async (reviews) => {
    if (!reviews.length) return setNotice({ kind: 'error', text: 'Add a review or choose a CSV with a review column.' })
    setBusy('analyze')
    try {
      const response = await fetch(`${API}/api/analyze`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'include', body: JSON.stringify({ reviews, model: selectedModel }) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not analyze the reviews.')
      setResults(data.results); setWordcloudImage(data.wordcloud_image || null); setNotice({ kind: 'success', text: `${data.count.toLocaleString()} ${data.count === 1 ? 'review' : 'reviews'} analyzed with ${data.model}.` })
    } catch (error) { setNotice({ kind: 'error', text: error.message || 'Could not reach the API. Is the Python server running?' }) }
    finally { setBusy('') }
  }

  const analyzeFile = async () => {
    try { await runAnalysis(parseCsv(await file.text())) }
    catch (error) { setNotice({ kind: 'error', text: error.message }) }
  }
  const submitAuth = async (event) => {
    event.preventDefault()
    setAuthBusy(true)
    try {
      if (authMode === 'register' && authStage === 'verification') {
        const response = await fetch(`${API}/api/auth/verify`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'include',
          body: JSON.stringify({ email: authEmail, code: verificationCode }),
        })
        const data = await response.json()
        if (!response.ok) throw new Error(data.detail || 'Could not confirm your email.')
        setAccount({ username: data.username }); setAuthOpen(false); setAuthPassword(''); setVerificationCode('')
        setNotice({ kind: 'success', text: 'Email confirmed. Your account is ready.' })
        return
      }
      const response = await fetch(`${API}/api/auth/${authMode === 'login' ? 'login' : 'register'}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'include',
        body: JSON.stringify(authMode === 'login'
          ? { username: authUsername, password: authPassword }
          : { username: authUsername, email: authEmail, password: authPassword }),
      })
      const data = await response.json()
      if (!response.ok) {
        const error = new Error(data.detail || 'Could not sign in.')
        error.status = response.status
        throw error
      }
      if (authMode === 'register') {
        setAuthEmail(data.email); setAuthStage('verification'); setVerificationCode('')
        setNotice({ kind: 'success', text: `Confirmation code sent to ${data.email}. Check your inbox and spam folder.` })
      } else {
        setAccount({ username: data.username }); setAuthOpen(false); setAuthPassword('')
        setNotice({ kind: 'success', text: 'You are signed in.' })
      }
    } catch (error) { setNotice({ kind: 'error', text: error.message || 'Could not reach the API.' }) }
    finally { setAuthBusy(false) }
  }
  const resendVerification = async () => {
    setAuthBusy(true)
    try {
      const response = await fetch(`${API}/api/auth/resend-verification`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'include',
        body: JSON.stringify({ email: authEmail }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not resend the code.')
      setNotice({ kind: 'success', text: `A new confirmation code was sent to ${data.email}.` })
    } catch (error) { setNotice({ kind: 'error', text: error.message || 'Could not reach the API.' }) }
    finally { setAuthBusy(false) }
  }
  const signOut = async () => {
    await fetch(`${API}/api/auth/logout`, { method: 'POST', credentials: 'include' }).catch(() => {})
    setAccount(null); setTab('overview'); setNotice({ kind: 'success', text: 'You are signed out.' })
  }
  const saveHistory = async () => {
    try {
      const items = results.map(({ review, sentiment, topic }) => ({ review, sentiment, topic }))
      let savedCount = 0
      for (let index = 0; index < items.length; index += 500) {
        const response = await fetch(`${API}/api/history`, { method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ rows: items.slice(index, index + 500) }) })
        const data = await response.json()
        if (!response.ok) throw new Error(data.detail || 'Could not save history.')
        savedCount += data.saved
      }
      const saved = await fetch(`${API}/api/history`, { credentials: 'include' }).then(r => r.json())
      setHistoryRows(saved.rows || []); setNotice({ kind: 'success', text: `${savedCount} reviews saved to your history.` })
    } catch (error) { setNotice({ kind: 'error', text: error.message || 'Could not save history.' }) }
  }
  const removeHistory = async (id) => {
    try {
      const response = await fetch(`${API}/api/history/${id}`, { method: 'DELETE', credentials: 'include' })
      if (!response.ok) throw new Error('Could not delete this history item.')
      setHistoryRows(current => current.filter(row => row.id !== id))
    } catch (error) { setNotice({ kind: 'error', text: error.message }) }
  }
  const trainTransformer = async () => {
    if (!trainingFile) return setNotice({ kind: 'error', text: 'Choose the labelled training CSV first.' })
    setBusy('transformer')
    try {
      const body = new FormData(); body.append('file', trainingFile)
      const response = await fetch(`${API}/api/train-transformer`, { method: 'POST', body, credentials: 'include' })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not start transformer training.')
      await refreshStatus(); setTab('models')
      setNotice({ kind: 'success', text: 'DistilBERT fine-tuning started. This can take several minutes.' })
    } catch (error) { setNotice({ kind: 'error', text: error.message || 'Could not start transformer training.' }) }
    finally { setBusy('') }
  }
  const distribution = useMemo(() => ['Positive', 'Neutral', 'Negative'].map(name => ({ name, value: results.filter(row => row.sentiment === name).length })), [results])
  const topicCounts = useMemo(() => [...new Set([...results.map(row => row.topic), ...Object.keys(keywords)])].map((name, i) => ({ name, count: results.filter(row => row.topic === name).length, fill: topicColors[i % topicColors.length] })), [results, keywords])
  const negatives = results.filter(row => row.sentiment === 'Negative').slice(0, 6)
  const sentimentCount = (label) => results.filter(row => row.sentiment === label).length
  const currentKeywords = keywords[keywordTopic] || []

  return <div className="app-shell min-h-screen">
    {menuOpen && <button className="sidebar-overlay" aria-label="Close navigation menu" onClick={() => setMenuOpen(false)} />}
    <aside id="main-navigation" className={cx('sidebar', menuOpen && 'sidebar-open')} aria-label="Main navigation">
      <div className="brand"><div className="brand-mark"><Search size={20} strokeWidth={2.4} /></div><div><span>Feedback</span><b>Lens</b></div><button className="sidebar-close" aria-label="Close navigation menu" onClick={() => setMenuOpen(false)}><X size={18}/></button></div>
      <div className="side-label">WORKSPACE</div>
      <button className={cx('nav-item', tab === 'overview' && 'active')} onClick={() => { setTab('overview'); setMenuOpen(false) }}><LayoutDashboard size={17} />Overview</button>
      <button className={cx('nav-item', tab === 'models' && 'active')} onClick={() => { setTab('models'); setMenuOpen(false) }}><Activity size={17} />Model health</button>
      <button className={cx('nav-item', tab === 'history' && 'active')} onClick={() => { setTab('history'); setMenuOpen(false) }}><Clock3 size={17} />Saved history</button>
      <div className="side-divider" />
      <div className="side-label">GET STARTED</div>
      <div className="setup-progress"><span className={status.trained ? 'done' : 'step-current'}>{status.trained ? <Check size={12} /> : '1'}</span><div><b>Train your models</b><small>Upload labelled reviews</small></div></div>
      <div className="setup-progress"><span className={results.length ? 'done' : ''}>{results.length ? <Check size={12} /> : '2'}</span><div><b>Analyze feedback</b><small>Explore customer themes</small></div></div>
      <div className="sidebar-bottom"><div className="help-mark"><CircleHelp size={16} /></div><div><b>Need a hand?</b><small>See the project README</small></div><ArrowRight size={14} className="help-arrow" /></div>
    </aside>

    <main className="main-area">
      <header className="topbar flex items-center justify-between"><button className="menu-toggle" aria-label="Open navigation menu" aria-controls="main-navigation" aria-expanded={menuOpen} onClick={() => setMenuOpen(true)}><Menu size={20}/></button><div className="breadcrumb">Workspace <span>/</span> <b>{tab === 'overview' ? 'Overview' : tab === 'models' ? 'Model health' : 'Saved history'}</b></div><div className="topbar-right flex items-center gap-2"><span className="live-dot" /><span className="topbar-status">{status.trained ? 'Models ready' : 'Waiting for training data'}</span>{account ? <><span className="account-name">{account.username}</span><button className="account-button" onClick={signOut} aria-label="Sign out"><LogOut size={15}/><span>Sign out</span></button></> : <button className="account-button" onClick={() => {setAuthMode('login');setAuthOpen(true)}}><LogIn size={15}/><span>Sign in</span></button>}</div></header>
      <div className="page-content mx-auto w-full">
        <div className="welcome-row"><div><div className="eyebrow"><Sparkles size={13} />CUSTOMER VOICE, MADE CLEAR</div><h1>{tab === 'overview' ? 'Feedback overview' : tab === 'models' ? 'Model health' : 'Saved history'}</h1><p>See how your customers feel, and what they’re talking about.</p></div><div className="welcome-action"><span className={cx('status-badge', status.trained ? 'ready' : '')}><span />{status.trained ? `Trained on ${status.training_rows.toLocaleString()} reviews` : 'Models not trained'}</span></div></div>

        <GlassCard className="ingest-card">
          <SectionTitle icon={CloudUpload} title="Bring in your data" detail="Train with labelled reviews, then analyze new customer feedback." />
          <div className="ingest-grid">
            <div className="ingest-panel"><div className="step-label"><span>01</span> TRAIN THE MODELS</div><label className="language-select">Text style<select value={selectedLanguage} onChange={e => setSelectedLanguage(e.target.value)}><option value="english">English</option><option value="pidgin">Nigerian English & Pidgin</option></select></label><label className="language-select">Features<select value={selectedFeature} onChange={e => setSelectedFeature(e.target.value)}><option value="tfidf">TF-IDF (recommended)</option><option value="word2vec">Word2Vec (Gensim optional)</option></select></label>{selectedFeature === 'word2vec' && <p className="feature-help">Install <code>requirements-word2vec.txt</code> before choosing Word2Vec.</p>}<div className="upload-control" onClick={() => trainRef.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); const dropped = e.dataTransfer.files?.[0]; if (dropped) setTrainingFile(dropped) }}><input ref={trainRef} type="file" accept=".csv,text/csv" onChange={e => setTrainingFile(e.target.files?.[0] || null)} hidden /><div className="upload-icon"><Upload size={17} /></div><div className="upload-copy"><b>{trainingFile?.name || 'Choose labelled training CSV'}</b><span>{trainingFile ? 'Ready to train' : 'Click to browse or drag a file here'}</span></div><span className="csv-tag">CSV</span></div><button className="primary-button train-button" disabled={busy === 'train' || status.transformer_job?.state === 'training' || (status.require_account_for_training && !account)} onClick={train}>{busy === 'train' ? <><LoaderCircle className="spin" size={16} />Training…</> : <><Sparkles size={15} />{status.trained ? 'Retrain models' : 'Train FeedbackLens'}</>}</button>{status.require_account_for_training && !account && <button className="training-signin" onClick={() => {setAuthMode('login');setAuthOpen(true)}}>Sign in to train models</button>}<p className="helper-note"><ShieldCheck size={13} /> Needs <code>review</code>, <code>sentiment</code>, and <code>topic</code> columns</p></div>
            <div className="ingest-panel analyze-panel"><div className="step-label"><span>02</span> ANALYZE REVIEWS</div><textarea value={review} onChange={e => setReview(e.target.value)} placeholder="Paste a customer review to get started…" rows="3"/><label className="model-select">Sentiment model<select value={selectedModel} onChange={e => setSelectedModel(e.target.value)}>{['Logistic Regression','Naive Bayes','Linear SVM'].map(model => <option key={model}>{model}</option>)}</select></label><div className="analyze-actions"><button className="primary-button" disabled={!status.trained || busy === 'analyze'} onClick={() => runAnalysis([review])}>{busy === 'analyze' ? <LoaderCircle className="spin" size={16} /> : <><Search size={15} />Analyze review</>}</button><span>or</span><button className="upload-link" onClick={() => inputRef.current?.click()}><FileText size={15} />Upload CSV</button><input ref={inputRef} type="file" accept=".csv,text/csv" hidden onChange={e => setFile(e.target.files?.[0] || null)} /></div>{file && <div className="picked-file"><span><FileText size={13} />{file.name}</span><button onClick={() => setFile(null)} aria-label="Remove file"><X size={14} /></button><button className="file-run" disabled={!status.trained || busy === 'analyze'} onClick={analyzeFile}>Analyze file <ArrowRight size={13} /></button></div>}</div>
          </div>
        </GlassCard>

        {tab === 'overview' ? <>
          <div className="metrics-grid grid grid-cols-2 md:grid-cols-4 gap-3"><MetricCard label="Reviews analyzed" value={results.length.toLocaleString()} note="In this session" icon={MessageSquareText} color="#8c85ff"/><MetricCard label="Positive" value={sentimentCount('Positive').toLocaleString()} note={results.length ? `${Math.round(sentimentCount('Positive') / results.length * 100)}% of reviews` : 'No reviews yet'} icon={ThumbsUp} color="#5de0b0"/><MetricCard label="Neutral" value={sentimentCount('Neutral').toLocaleString()} note={results.length ? `${Math.round(sentimentCount('Neutral') / results.length * 100)}% of reviews` : 'No reviews yet'} icon={Activity} color="#90a4c8"/><MetricCard label="Negative" value={sentimentCount('Negative').toLocaleString()} note={results.length ? `${Math.round(sentimentCount('Negative') / results.length * 100)}% of reviews` : 'No reviews yet'} icon={ThumbsDown} color="#ff7d91"/></div>
          <div className="charts-grid"><GlassCard className="chart-card"><div className="card-heading"><div><h3>Sentiment distribution</h3><p>How customers feel about their experience</p></div><span className="chart-menu"><ChevronDown size={14} /> All reviews</span></div>{results.length ? <div className="sentiment-chart"><div className="donut-wrap"><PlotView data={[{type:'pie',labels:distribution.map(item=>item.name),values:distribution.map(item=>item.value),hole:.68,sort:false,marker:{colors:distribution.map(item=>sentimentColors[item.name])},textinfo:'none',hovertemplate:'%{label}: %{value}<extra></extra>'}]} layout={{height:145,margin:{l:2,r:2,t:2,b:2},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',showlegend:false,annotations:[{text:`<b>${results.length}</b><br><span style="font-size:10px">reviews</span>`,showarrow:false,font:{color:'#edf1f8',size:18}}]}}/></div><div className="legend-list">{distribution.map(item => <div className="legend-row" key={item.name}><span className="legend-dot" style={{ background: sentimentColors[item.name] }} /><span>{item.name}</span><b>{item.value}</b><small>{Math.round(item.value / results.length * 100)}%</small></div>)}</div></div> : <EmptyChart icon={Activity} text="Your sentiment chart will appear after analyzing reviews."/>}</GlassCard>
          <GlassCard className="chart-card"><div className="card-heading"><div><h3>Topics customers mention</h3><p>Review volume by subject</p></div><span className="chart-menu">By topic <ChevronDown size={14} /></span></div>{results.length ? <div className="bar-wrap"><PlotView data={[{type:'bar',orientation:'h',x:topicCounts.map(item=>item.count),y:topicCounts.map(item=>item.name),marker:{color:topicCounts.map(item=>item.fill)},hovertemplate:'%{y}: %{x} reviews<extra></extra>'}]} layout={{height:164,margin:{l:115,r:12,t:4,b:22},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',showlegend:false,xaxis:{rangemode:'tozero',dtick:1,gridcolor:'rgba(255,255,255,.07)',zeroline:false,tickfont:{color:'#8692a8',size:10}},yaxis:{autorange:'reversed',automargin:true,tickfont:{color:'#bdc7d8',size:10},gridcolor:'rgba(0,0,0,0)'}}}/></div> : <EmptyChart icon={BarChart3} text="Topic counts will appear once reviews are analyzed."/>}</GlassCard></div>
          <GlassCard className="wordcloud-card"><div className="card-heading"><div><h3>Review word cloud</h3><p>Frequent words in this batch of feedback</p></div><span className="chart-menu">WordCloud + Matplotlib</span></div>{wordcloudImage ? <img className="wordcloud-image" src={wordcloudImage} alt="Word cloud of words from the analyzed customer reviews"/> : <EmptyChart icon={Sparkles} text="Analyze reviews to generate a word cloud."/>}</GlassCard>
          <div className="bottom-grid"><GlassCard className="keyword-card"><div className="card-heading"><div><h3>Topic keywords</h3><p>Terms that help define each topic</p></div><select value={keywordTopic} onChange={e => setKeywordTopic(e.target.value)} disabled={!Object.keys(keywords).length}>{Object.keys(keywords).length ? Object.keys(keywords).map(topic => <option key={topic}>{topic}</option>) : <option>Train models first</option>}</select></div><div className="keyword-chips">{currentKeywords.length ? currentKeywords.map((word, index) => <span key={word} className={`keyword-chip color-${index % 5}`}>{word}</span>) : <span className="empty-inline">Train your models to extract keywords.</span>}</div></GlassCard><GlassCard className="negative-card"><div className="card-heading"><div><h3>Needs attention</h3><p>Your most negative feedback</p></div><span className="negative-count">{negatives.length}<small> / {sentimentCount('Negative')}</small></span></div>{negatives.length ? <div className="negative-list">{negatives.slice(0, 3).map((row, i) => <div className="negative-row" key={`${i}-${row.review}`}><span className="negative-indicator"/><div><p>{row.review}</p><span>{row.topic}</span></div></div>)}</div> : <div className="empty-inline">Negative reviews will be listed here.</div>}</GlassCard></div>
          {negatives.length > 0 && <GlassCard className="reply-card"><div className="card-heading"><div><h3>Suggested reply</h3><p>An editable starting point for negative feedback</p></div><span className="reply-label"><Sparkles size={12}/>Draft</span></div><blockquote>{negatives[0].suggested_reply || 'Thank you for sharing this with us. Please contact our support team through our official help channel so they can look into it.'}</blockquote><button className="secondary-button" onClick={() => navigator.clipboard.writeText(negatives[0].suggested_reply || '').then(() => setNotice({kind:'success',text:'Reply copied. You can edit it before using.'})).catch(() => setNotice({kind:'error',text:'Clipboard is unavailable in this browser.'}))}><Copy size={14}/>Copy reply</button></GlassCard>}
          <GlassCard className="results-card"><div className="card-heading"><div><h3>Recent analysis</h3><p>Review labels from your current session</p></div><div className="results-actions">{account && <button className="secondary-button" disabled={!results.length} onClick={saveHistory}><Clock3 size={14}/>Save history</button>}<button className="secondary-button" disabled={!results.length} onClick={() => downloadCsv(results)}><ArrowDownToLine size={15}/>Export CSV</button></div></div>{results.length ? <div className="table-scroll"><table><thead><tr><th>REVIEW</th><th>SENTIMENT</th><th>TOPIC</th>{status.transformer_available && <th>DISTILBERT</th>}</tr></thead><tbody>{results.slice(-8).reverse().map((row, i) => <tr key={`${i}-${row.review}`}><td className="review-cell">{row.review}</td><td><SentimentPill value={row.sentiment}/></td><td><span className="topic-pill">{row.topic}</span></td>{status.transformer_available && <td>{row.transformer_sentiment || '—'}</td>}</tr>)}</tbody></table></div> : <div className="empty-table"><div className="empty-file"><FileText size={19}/></div><b>No reviews to show yet</b><span>Analyze a review above to see the results here.</span></div>}</GlassCard>
        </> : tab === 'models' ? <ModelHealth metrics={metrics} transformerMetrics={status.transformer_metrics} transformerJob={status.transformer_job} trainingRows={status.training_rows} trainTransformer={trainTransformer} busy={busy} trainingFile={trainingFile} language={status.language} featureMethod={status.feature_method} account={account} requireAccount={status.require_account_for_training} onSignIn={() => {setAuthMode('login');setAuthOpen(true)}}/> : <SavedHistory account={account} rows={historyRows} onSignIn={() => {setAuthMode('login');setAuthOpen(true)}} onDelete={removeHistory}/>}
        <footer className="footer"><span>FeedbackLens <b>·</b> Customer voice, made clear</span><span>Predictions depend on your training data quality.</span></footer>
      </div>
    </main>
    {notice && <div className={cx('toast', notice.kind)}><span>{notice.kind === 'error' ? <X size={15}/> : <Check size={15}/>}</span>{notice.text}<button onClick={() => setNotice(null)}><X size={14}/></button></div>}
    {authOpen && <AuthDialog mode={authMode} setMode={(mode) => { setAuthMode(mode); setAuthStage('credentials'); setVerificationCode('') }} stage={authStage} email={authEmail} setEmail={setAuthEmail} code={verificationCode} setCode={setVerificationCode} busy={authBusy} onResend={resendVerification} username={authUsername} setUsername={setAuthUsername} password={authPassword} setPassword={setAuthPassword} onSubmit={submitAuth} onBack={() => setAuthStage('credentials')} onClose={() => setAuthOpen(false)}/>}
  </div>
}

function EmptyChart({ icon: Icon, text }) {
  return <div className="empty-chart"><div><Icon size={21}/></div><p>{text}</p></div>
}

function PlotView({ data, layout }) {
  const plotRef = useRef(null)
  useEffect(() => {
    if (!plotRef.current) return undefined
    if (!window.Plotly) return undefined
    window.Plotly.react(plotRef.current, data, layout, { responsive: true, displayModeBar: false, scrollZoom: false })
    return () => { if (plotRef.current && window.Plotly) window.Plotly.purge(plotRef.current) }
  }, [data, layout])
  return <div ref={plotRef} className="plotly-chart" />
}

function ModelHealth({ metrics, transformerMetrics, transformerJob, trainingRows, trainTransformer, busy, trainingFile, language, featureMethod, account, requireAccount, onSignIn }) {
  const comparison = { ...metrics, ...(transformerMetrics ? { DistilBERT: transformerMetrics } : {}) }
  return <div className="model-panels">
    <GlassCard className="health-card"><SectionTitle icon={Gauge} title="Model comparison" detail={`Sentiment scores · ${featureMethod === 'word2vec' ? 'Word2Vec embeddings' : 'TF-IDF features'}.`}/>{Object.keys(comparison).length ? <><p className="health-explainer">Logistic Regression, Naive Bayes and Linear SVM use the same stratified holdout. Keep your separate local review set untouched until tuning is finished.</p><div className="table-scroll"><table><thead><tr><th>MODEL</th>{Object.keys(Object.values(comparison)[0] || {}).map(metric => <th key={metric}>{metric.toUpperCase()}</th>)}</tr></thead><tbody>{Object.entries(comparison).map(([name, values]) => <tr key={name}><td><b>{name}</b></td>{Object.entries(values).map(([metric, score]) => <td key={metric}>{(score * 100).toFixed(1)}%</td>)}</tr>)}</tbody></table></div><div className="goal-note"><ShieldCheck size={16}/><span>Project goals: 80% accuracy and 75% macro F1. Report the real test size and scores.</span></div></> : <EmptyChart icon={Gauge} text="Train with enough labelled examples in each sentiment class to view model scores."/>}</GlassCard>
    <GlassCard className="transformer-card"><SectionTitle icon={BrainCircuit} title="Transformer experiment" detail="Optional DistilBERT sentiment model fine-tuning."/><p className="health-explainer">Fine-tunes the pretrained DistilBERT model and compares it with the classical models above. Training can take several minutes and needs the optional PyTorch and Transformers packages.</p><div className="transformer-actions"><button className="primary-button" disabled={!trainingFile || !trainingRows || transformerJob?.state === 'training' || busy === 'transformer' || (requireAccount && !account)} onClick={trainTransformer}>{transformerJob?.state === 'training' ? <><LoaderCircle className="spin" size={15}/>Fine-tuning…</> : <><BrainCircuit size={15}/> {transformerMetrics ? 'Fine-tune again' : 'Fine-tune DistilBERT'}</>}</button><span>{trainingFile ? `Using ${trainingFile.name}` : 'Select the labelled CSV in the training panel above.'}</span></div>{requireAccount && !account && <button className="training-signin" onClick={onSignIn}>Sign in to train models</button>}{transformerJob?.state === 'error' && <p className="transformer-error">{transformerJob.error} Install with <code>pip install -r requirements-transformers.txt</code>.</p>}{transformerJob?.state === 'training' && <p className="transformer-progress">Training in the API background. Keep the server running; this page checks for updates.</p>}{transformerMetrics && <div className="transformer-ready"><Check size={14}/>DistilBERT is ready. Predictions are included beside classical results.</div>}<div className="language-note"><b>Language setting:</b> {language === 'pidgin' ? 'Nigerian English & Pidgin' : 'English'}. Pidgin mode preserves local terms and normalizes a small set of common spellings. Add locally labeled Pidgin, Yoruba, Igbo or Hausa examples for better coverage; this setting does not translate those languages.</div></GlassCard>
  </div>
}

function SavedHistory({ account, rows, onSignIn, onDelete }) {
  if (!account) return <GlassCard className="history-card"><SectionTitle icon={Clock3} title="Saved review history" detail="Keep analysis results with your account so they are available next time."/><p className="health-explainer">Saved reviews may contain customer information. Only save text you are allowed to store, and remove items when you no longer need them.</p><button className="primary-button" onClick={onSignIn}><LogIn size={15}/>Sign in or create an account</button></GlassCard>
  return <GlassCard className="history-card"><div className="card-heading"><SectionTitle icon={Clock3} title="Saved review history" detail={`Signed in as ${account.username} · latest ${rows.length} saved reviews`}/></div><p className="health-explainer">History is stored in the app database and tied to your account. Delete entries you no longer need.</p>{rows.length ? <div className="table-scroll"><table><thead><tr><th>REVIEW</th><th>SENTIMENT</th><th>TOPIC</th><th>DATE SAVED</th><th></th></tr></thead><tbody>{rows.map(row => <tr key={row.id}><td className="review-cell">{row.review}</td><td><SentimentPill value={row.sentiment}/></td><td><span className="topic-pill">{row.topic}</span></td><td>{new Date(row.created_at).toLocaleDateString()}</td><td><button className="delete-history" aria-label="Delete saved review" onClick={() => onDelete(row.id)}><Trash2 size={14}/></button></td></tr>)}</tbody></table></div> : <EmptyChart icon={Clock3} text="No saved results yet. Analyze reviews and choose Save history."/>}</GlassCard>
}

function AuthDialog({ mode, setMode, stage, email, setEmail, code, setCode, busy, onResend, username, setUsername, password, setPassword, onSubmit, onBack, onClose }) {
  const verifying = mode === 'register' && stage === 'verification'
  return <div className="auth-backdrop" role="presentation" onMouseDown={event => { if (event.target === event.currentTarget) onClose() }}><form className="auth-dialog" onSubmit={onSubmit}><button className="auth-close" type="button" aria-label="Close" onClick={onClose}><X size={17}/></button><div className="auth-brand"><div className="brand-mark"><Search size={18}/></div><span>Feedback<b>Lens</b></span></div><h2>{verifying ? 'Confirm your email' : mode === 'login' ? 'Welcome back' : 'Create your account'}</h2><p>{verifying ? `Enter the six-digit code sent to ${email}. It expires in 10 minutes.` : mode === 'login' ? 'Sign in to save and revisit your review analysis.' : 'Add an email address so we can send a sign-up confirmation code.'}</p>{verifying ? <><label>Confirmation code<input autoComplete="one-time-code" inputMode="numeric" pattern="[0-9]{6}" maxLength={6} value={code} onChange={event => setCode(event.target.value.replace(/\D/g, '').slice(0, 6))} required placeholder="6-digit code"/></label><button className="primary-button auth-submit" type="submit" disabled={busy}>{busy ? 'Checking…' : 'Confirm email'}</button><div className="auth-switch"><button type="button" onClick={onResend} disabled={busy}>Resend code</button><span> · </span><button type="button" onClick={onBack}>Change sign-up details</button></div></> : <><label>Username<input autoComplete="username" value={username} onChange={event => setUsername(event.target.value)} minLength={3} maxLength={32} required placeholder="Your username"/></label>{mode === 'register' && <label>Email address<input type="email" autoComplete="email" value={email} onChange={event => setEmail(event.target.value)} maxLength={254} required placeholder="you@example.com"/>}</label>}<label>Password<input autoComplete={mode === 'login' ? 'current-password' : 'new-password'} type="password" value={password} onChange={event => setPassword(event.target.value)} minLength={mode === 'login' ? 1 : 12} maxLength={1024} required placeholder={mode === 'login' ? 'Your password' : 'At least 12 characters'}/></label><button className="primary-button auth-submit" type="submit" disabled={busy}>{busy ? 'Please wait…' : mode === 'login' ? <><LogIn size={15}/>Sign in</> : 'Send confirmation code'}</button><div className="auth-switch">{mode === 'login' ? 'New to FeedbackLens?' : 'Already have an account?'} <button type="button" onClick={() => setMode(mode === 'login' ? 'register' : 'login')}>{mode === 'login' ? 'Create account' : 'Sign in'}</button></div></>}</form></div>
}
