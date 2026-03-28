import React, { useState, useCallback } from 'react';
import axios from 'axios';
import FileUpload from './components/FileUpload';
import RiskSummary from './components/RiskSummary';
import ClauseCard from './components/ClauseCard';
import './styles/App.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function App() {
  const [file, setFile] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [activeFilter, setActiveFilter] = useState('ALL');

  // Handle file selection from FileUpload component
  const handleFileSelect = useCallback((selectedFile) => {
    setFile(selectedFile);
    setError(null);
    setResults(null);
    setUploadProgress(0);
  }, []);

  // Submit file for analysis
  const handleAnalyze = useCallback(async () => {
    if (!file) {
      setError('Please select a file to analyze.');
      return;
    }

    const formData = new FormData();
    formData.append('file', file);

    setAnalyzing(true);
    setError(null);
    setResults(null);
    setUploadProgress(0);

    try {
      const response = await axios.post(`${API_BASE_URL}/analyze`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 300000, // 5 minute timeout for large documents
        onUploadProgress: (progressEvent) => {
          if (progressEvent.total) {
            const percent = Math.round(
              (progressEvent.loaded * 100) / progressEvent.total
            );
            setUploadProgress(percent);
          }
        },
      });

      setResults(response.data);
    } catch (err) {
      console.error('Analysis error:', err);

      if (err.code === 'ECONNABORTED') {
        setError(
          'Analysis timed out. The document may be too large or the server is busy. ' +
          'Please try again with a smaller document.'
        );
      } else if (err.response) {
        const detail = err.response.data?.detail || 'Analysis failed';
        const status = err.response.status;
        if (status === 415) {
          setError(
            'Unsupported file type. Please upload a PDF or DOCX document.'
          );
        } else if (status === 413) {
          setError(
            'File is too large. Maximum size is 50MB.'
          );
        } else if (status === 422) {
          setError(
            `Document processing failed: ${detail}`
          );
        } else if (status === 503) {
          setError(
            'Analysis service is temporarily unavailable. Please try again later.'
          );
        } else {
          setError(`Analysis failed (${status}): ${detail}`);
        }
      } else if (err.request) {
        setError(
          'Cannot connect to the analysis server. ' +
          'Please ensure the backend is running on port 8000.'
        );
      } else {
        setError(`Unexpected error: ${err.message}`);
      }
    } finally {
      setAnalyzing(false);
      setUploadProgress(0);
    }
  }, [file]);

  // Reset to initial state
  const handleReset = useCallback(() => {
    setFile(null);
    setResults(null);
    setError(null);
    setAnalyzing(false);
    setUploadProgress(0);
    setActiveFilter('ALL');
  }, []);

  // Filter issues by risk level
  const getFilteredIssues = () => {
    if (!results?.issues) return [];
    if (activeFilter === 'ALL') return results.issues;
    return results.issues.filter(
      (issue) => issue.risk_level === activeFilter
    );
  };

  const filteredIssues = getFilteredIssues();

  // Count issues per risk level
  const riskCounts = results?.issues?.reduce((acc, issue) => {
    acc[issue.risk_level] = (acc[issue.risk_level] || 0) + 1;
    return acc;
  }, {}) || {};

  return (
    <div className="app">
      {/* ===== Header ===== */}
      <header className="app-header">
        <div className="header-content">
          <div className="header-brand">
            <div className="header-logo">
              <svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect width="32" height="32" rx="8" fill="#6366f1"/>
                <path d="M8 10h16M8 16h12M8 22h8" stroke="white" strokeWidth="2.5" strokeLinecap="round"/>
                <circle cx="24" cy="22" r="4" fill="#f59e0b" stroke="white" strokeWidth="1.5"/>
                <path d="M22.5 22l1 1 2-2" stroke="white" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
              </svg>
            </div>
            <div>
              <h1 className="header-title">Legal Contract Risk Analyzer</h1>
              <p className="header-subtitle">AI-powered risk identification with RAG grounding</p>
            </div>
          </div>
          {results && (
            <button className="btn btn-secondary" onClick={handleReset}>
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/>
                <path d="M21 3v5h-5"/>
                <path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/>
                <path d="M8 16H3v5"/>
              </svg>
              Analyze Another
            </button>
          )}
        </div>
      </header>

      {/* ===== Main Content ===== */}
      <main className="app-main">
        {/* Error banner */}
        {error && (
          <div className="error-banner" role="alert">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="10"/>
              <line x1="12" y1="8" x2="12" y2="12"/>
              <line x1="12" y1="16" x2="12.01" y2="16"/>
            </svg>
            <span>{error}</span>
            <button
              className="error-dismiss"
              onClick={() => setError(null)}
              aria-label="Dismiss error"
            >
              ×
            </button>
          </div>
        )}

        {/* Loading overlay */}
        {analyzing && (
          <div className="analyzing-overlay">
            <div className="analyzing-card">
              <div className="analyzing-spinner">
                <div className="spinner-ring"></div>
                <div className="spinner-ring spinner-ring--delay"></div>
              </div>
              <h3 className="analyzing-title">Analyzing Contract</h3>
              <p className="analyzing-subtitle">
                Running AI risk analysis pipeline...
              </p>
              <div className="analyzing-steps">
                <div className="step step--active">
                  <span className="step-dot"></span>
                  Chunking &amp; embedding document
                </div>
                <div className="step step--active">
                  <span className="step-dot"></span>
                  Retrieving relevant clauses
                </div>
                <div className="step step--active">
                  <span className="step-dot"></span>
                  Analyzing risks with LLM
                </div>
                <div className="step step--active">
                  <span className="step-dot"></span>
                  Validating with guardrails
                </div>
              </div>
              {uploadProgress > 0 && uploadProgress < 100 && (
                <div className="upload-progress">
                  <div className="progress-bar">
                    <div
                      className="progress-fill"
                      style={{ width: `${uploadProgress}%` }}
                    />
                  </div>
                  <span className="progress-label">Uploading: {uploadProgress}%</span>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Upload view (no results yet) */}
        {!results && !analyzing && (
          <div className="upload-view">
            <div className="upload-hero">
              <h2 className="upload-hero-title">
                Identify Legal Risks in Seconds
              </h2>
              <p className="upload-hero-desc">
                Upload any contract document (PDF or DOCX) and our AI will
                analyze it for liability issues, unfair clauses, payment risks,
                IP concerns, and more — with grounded explanations and
                suggested fixes.
              </p>
            </div>

            <FileUpload
              onFileSelect={handleFileSelect}
              onAnalyze={handleAnalyze}
              selectedFile={file}
              analyzing={analyzing}
            />

            {/* Feature highlights */}
            <div className="feature-grid">
              {[
                {
                  icon: '🔍',
                  title: 'RAG-Grounded Analysis',
                  desc: 'Every finding is verified against the actual contract text using retrieval-augmented generation'
                },
                {
                  icon: '⚡',
                  title: 'LangGraph Orchestration',
                  desc: 'Multi-step workflow with automatic retry and confidence validation for reliable results'
                },
                {
                  icon: '🛡️',
                  title: 'Guardrails Validation',
                  desc: 'Built-in hallucination detection with fuzzy-match grounding checks on all outputs'
                },
                {
                  icon: '📊',
                  title: 'Structured Risk Reports',
                  desc: 'Color-coded risk levels with clause-level explanations and specific fix recommendations'
                },
              ].map((feat) => (
                <div key={feat.title} className="feature-card">
                  <span className="feature-icon">{feat.icon}</span>
                  <h3 className="feature-title">{feat.title}</h3>
                  <p className="feature-desc">{feat.desc}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Results view */}
        {results && !analyzing && (
          <div className="results-view">
            {/* Summary */}
            <RiskSummary result={results} />

            {/* Warnings */}
            {results.warnings && results.warnings.length > 0 && (
              <div className="warnings-panel">
                <div className="warnings-header">
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                    <line x1="12" y1="9" x2="12" y2="13"/>
                    <line x1="12" y1="17" x2="12.01" y2="17"/>
                  </svg>
                  Analysis Notices ({results.warnings.length})
                </div>
                <ul className="warnings-list">
                  {results.warnings.map((warning, idx) => (
                    <li key={idx} className="warning-item">{warning}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Issues section */}
            <div className="issues-section">
              <div className="issues-header">
                <h2 className="issues-title">
                  Identified Risk Issues
                  <span className="issues-count">{results.total_issues}</span>
                </h2>

                {/* Filter tabs */}
                <div className="filter-tabs" role="tablist">
                  {[
                    { key: 'ALL', label: 'All', count: results.total_issues },
                    { key: 'CRITICAL', label: 'Critical', count: riskCounts.CRITICAL || 0 },
                    { key: 'HIGH', label: 'High', count: riskCounts.HIGH || 0 },
                    { key: 'MEDIUM', label: 'Medium', count: riskCounts.MEDIUM || 0 },
                    { key: 'LOW', label: 'Low', count: riskCounts.LOW || 0 },
                  ].map((tab) => (
                    <button
                      key={tab.key}
                      role="tab"
                      aria-selected={activeFilter === tab.key}
                      className={`filter-tab filter-tab--${tab.key.toLowerCase()} ${
                        activeFilter === tab.key ? 'filter-tab--active' : ''
                      }`}
                      onClick={() => setActiveFilter(tab.key)}
                    >
                      {tab.label}
                      {tab.count > 0 && (
                        <span className="filter-tab-count">{tab.count}</span>
                      )}
                    </button>
                  ))}
                </div>
              </div>

              {/* Issue cards */}
              {filteredIssues.length === 0 ? (
                <div className="no-issues">
                  <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
                    <polyline points="22 4 12 14.01 9 11.01"/>
                  </svg>
                  <p>
                    {activeFilter === 'ALL'
                      ? 'No risk issues identified. This contract appears clean!'
                      : `No ${activeFilter.toLowerCase()} risk issues found.`}
                  </p>
                </div>
              ) : (
                <div className="issues-grid">
                  {filteredIssues.map((issue, idx) => (
                    <ClauseCard key={issue.issue_id || idx} issue={issue} index={idx} />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </main>

      {/* ===== Footer ===== */}
      <footer className="app-footer">
        <p>
          Legal Contract Risk Analyzer &mdash; Powered by LangGraph, LlamaIndex &amp; HuggingFace
        </p>
        <p className="footer-disclaimer">
          This tool provides AI-assisted analysis for informational purposes only.
          Always consult a qualified attorney for legal advice.
        </p>
      </footer>
    </div>
  );
}

export default App;
