import React, { useState } from 'react';
import RiskBadge from './RiskBadge';

function ConfidenceBar({ score }) {
  const pct = Math.round((score || 0) * 100);
  const getColor = () => {
    if (pct >= 85) return '#22c55e';
    if (pct >= 70) return '#3b82f6';
    if (pct >= 50) return '#eab308';
    return '#ef4444';
  };

  return (
    <div className="confidence-bar-container" title={`Confidence: ${pct}%`}>
      <div className="confidence-bar-bg">
        <div
          className="confidence-bar-fill"
          style={{
            width: `${pct}%`,
            backgroundColor: getColor(),
          }}
        />
      </div>
      <span className="confidence-pct">{pct}%</span>
    </div>
  );
}

function ClauseTypeIcon({ type }) {
  const icons = {
    LIABILITY: (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
      </svg>
    ),
    INDEMNIFICATION: (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <circle cx="12" cy="12" r="10"/>
        <path d="M12 8v4l3 3"/>
      </svg>
    ),
    TERMINATION: (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <circle cx="12" cy="12" r="10"/>
        <line x1="15" y1="9" x2="9" y2="15"/>
        <line x1="9" y1="9" x2="15" y2="15"/>
      </svg>
    ),
    CONFIDENTIALITY: (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>
        <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
      </svg>
    ),
    PAYMENT: (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <line x1="12" y1="1" x2="12" y2="23"/>
        <path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>
      </svg>
    ),
    INTELLECTUAL_PROPERTY: (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <circle cx="12" cy="12" r="10"/>
        <line x1="2" y1="12" x2="22" y2="12"/>
        <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>
      </svg>
    ),
    DISPUTE_RESOLUTION: (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M3 6h18M3 12h18M3 18h18"/>
      </svg>
    ),
    NON_COMPETE: (
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <circle cx="12" cy="12" r="10"/>
        <line x1="4.93" y1="4.93" x2="19.07" y2="19.07"/>
      </svg>
    ),
  };

  return icons[type] || (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
    </svg>
  );
}

function highlightText(text, maxLength = 300) {
  if (!text) return '';
  const display = text.length > maxLength
    ? text.slice(0, maxLength) + '...'
    : text;
  return display;
}

function ClauseCard({ issue, index }) {
  const [expanded, setExpanded] = useState(false);

  if (!issue) return null;

  const {
    clause_type,
    clause_text,
    risk_level,
    explanation,
    suggested_fix,
    confidence_score,
    page_number,
    section,
    grounded,
  } = issue;

  const formattedClauseType = (clause_type || 'OTHER')
    .replace(/_/g, ' ')
    .toLowerCase()
    .replace(/\b\w/g, (c) => c.toUpperCase());

  const cardClass = [
    'clause-card',
    `clause-card--${(risk_level || 'low').toLowerCase()}`,
    expanded ? 'clause-card--expanded' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <article className={cardClass} data-risk={risk_level}>
      {/* Card header */}
      <div
        className="clause-card-header"
        onClick={() => setExpanded(!expanded)}
        role="button"
        tabIndex={0}
        aria-expanded={expanded}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            setExpanded(!expanded);
          }
        }}
      >
        <div className="clause-card-left">
          {/* Issue number */}
          <span className="clause-card-index">{index + 1}</span>

          <div className="clause-card-meta">
            {/* Clause type */}
            <div className="clause-type-tag">
              <ClauseTypeIcon type={clause_type} />
              <span>{formattedClauseType}</span>
            </div>

            {/* Location info */}
            {(page_number || section) && (
              <div className="clause-location">
                {page_number && (
                  <span className="location-item">
                    <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                    </svg>
                    Page {page_number}
                  </span>
                )}
                {section && (
                  <span className="location-item">
                    <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <line x1="8" y1="6" x2="21" y2="6"/>
                      <line x1="8" y1="12" x2="21" y2="12"/>
                    </svg>
                    {section}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="clause-card-right">
          <RiskBadge level={risk_level} />

          {/* Grounding indicator */}
          {grounded === false && (
            <span
              className="grounding-indicator grounding-indicator--ungrounded"
              title="Could not verify this clause in the retrieved context"
            >
              <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
              </svg>
            </span>
          )}

          {/* Expand chevron */}
          <svg
            className={`expand-chevron ${expanded ? 'expand-chevron--up' : ''}`}
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            aria-hidden="true"
          >
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </div>
      </div>

      {/* Clause text preview (always visible) */}
      {clause_text && (
        <div className="clause-text-preview">
          <div className="clause-text-label">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
            </svg>
            Clause Text
          </div>
          <blockquote className="clause-quote">
            {expanded ? clause_text : highlightText(clause_text)}
          </blockquote>
        </div>
      )}

      {/* Expanded content */}
      {expanded && (
        <div className="clause-card-body">
          {/* Explanation */}
          <div className="clause-section">
            <h4 className="clause-section-title">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10"/>
                <line x1="12" y1="16" x2="12" y2="12"/>
                <line x1="12" y1="8" x2="12.01" y2="8"/>
              </svg>
              Why This Is Risky
            </h4>
            <p className="clause-explanation">{explanation}</p>
          </div>

          {/* Suggested fix */}
          <div className="clause-section clause-section--fix">
            <h4 className="clause-section-title">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>
              </svg>
              Suggested Fix
            </h4>
            <p className="clause-fix">{suggested_fix}</p>
          </div>

          {/* Confidence score */}
          <div className="clause-confidence">
            <span className="confidence-label">
              Analysis Confidence
            </span>
            <ConfidenceBar score={confidence_score} />
          </div>

          {/* Ungrounded warning */}
          {grounded === false && (
            <div className="ungrounded-warning">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                <line x1="12" y1="9" x2="12" y2="13"/>
                <line x1="12" y1="17" x2="12.01" y2="17"/>
              </svg>
              <span>
                This clause could not be fully verified against retrieved context.
                Review manually.
              </span>
            </div>
          )}
        </div>
      )}

      {/* Collapse hint when expanded */}
      {expanded && (
        <button
          className="clause-collapse-btn"
          onClick={() => setExpanded(false)}
          aria-label="Collapse clause details"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <polyline points="18 15 12 9 6 15"/>
          </svg>
          Collapse
        </button>
      )}
    </article>
  );
}

export default ClauseCard;
