import React from 'react'
import { createRoot } from 'react-dom/client'
import FeedbackLens from './FeedbackLens.jsx'
import './styles.css'

createRoot(document.getElementById('root')).render(
  <React.StrictMode><FeedbackLens /></React.StrictMode>,
)
