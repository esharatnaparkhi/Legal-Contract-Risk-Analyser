import React from 'react';
import RiskBadge from './RiskBadge';

function RiskScoreGauge({ score }) {
  // score is 0-10
  const pct = (score / 10) * 100;

  const getScoreColor = () => {
    if (score >= 8) return '#ef4444';  // red
    if (score >= 6) return '#f97316';  // orange
    if (score >= 4) return '#eab308';  // yellow
    if (score >= 2) return '#3b82f6';  // blue
    return '#22c55e';                  // green
  };

  const getScoreLabel = () => {
    if (score >= 8) return 'Critical Risk';
    if (score >= 6) return 'High Risk';
    if (score >= 4) return 'Medium Risk';
    if (score >= 2) return 'Low Risk';
    return 'Minimal Risk';
  };

  const color = getScoreColor();

  // SVG arc for gauge
  const radius = 70;
  const cx = 90;
  const cy = 90;
  const circumference = Math.PI * radius; // half circle
  const strokeDasharray = circumference;
  const strokeDashoffset = circumference - (pct / 100) * circumference;

  return (
    <div className="risk-gauge">
      <svg viewBox="0 0 180 100" className="gauge-svg" role="img" aria-label={`Risk score: ${score.toFixed(1)} out of 10`}>
        {/* Background arc */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke="var(--border-color)"
          strokeWidth="14"
          strokeLinecap="round"
        />
        {/* Colored arc */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke={color}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={strokeDasharray}
          strokeDashoffset={strokeDashoffset}
          style={{ transition: 'stroke-dashoffset 1s ease-in-out, stroke 0.3s' }}
        />
        {/* Score text */}
        <text x={cx} y={cy - 10} textAnchor="middle" className="gauge-score" fill={color}>
          {score.toFixed(1)}
        </text>
        <text x={cx} y={cy + 12} textAnchor="middle" className="gauge-out-of" fill="var(--text-muted)">
          / 10
        </text>
      </svg>
      <p className="gauge-label" style={{ color }}>{getScoreLabel()}</p>
    </div>
  );
}

function StatCard({ label, value, icon, colorClass }) {
  return (
    <div className={`stat-card ${colorClass || ''}`}>
      <div className="stat-icon">{icon}</div>
      <div className="stat-content">
        <span className="stat-value">{value}</span>
        <span className="stat-label">{label}</span>
      </div>
    </div>
  );
}

function RiskSummary({ result }) {
  if (!result) return null;

  const {
    filename,
    overall_risk_score,
    total_issues,
    high_risk_count,
    critical_count,
    processing_time,
    grounded,
    analyzed_at,
    document_length,
    chunks_indexed,
    issues,
  } = result;

  // Compute clause type distribution
  const clauseTypeCounts = issues?.reduce((acc, issue) => {
    acc[issue.clause_type] = (acc[issue.clause_type] || 0) + 1;
    return acc;
  }, {}) || {};

  const topClauseTypes = Object.entries(clauseTypeCounts)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 4);

  const formatDate = (isoStr) => {
    if (!isoStr) return 'Unknown';
    try {
      return new Date(isoStr).toLocaleString();
    } catch {
      return isoStr;
    }
  };

  const formatDocLength = (chars) => {
    if (!chars) return 'N/A';
    if (chars > 1000) return `${(chars / 1000).toFixed(1)}k chars`;
    return `${chars} chars`;
  };

  return (
    <div className="risk-summary">
      {/* Header */}
      <div className="summary-header">
        <div className="summary-file-info">
          <div className="summary-file-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
              <polyline points="14 2 14 8 20 8"/>
            </svg>
          </div>
          <div>
            <h2 className="summary-filename" title={filename}>{filename}</h2>
            <p className="summary-timestamp">
              Analyzed {formatDate(analyzed_at)}
            </p>
          </div>
        </div>

        <div className="summary-badges">
          {grounded ? (
            <span className="grounded-badge grounded-badge--yes">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
                <polyline points="22 4 12 14.01 9 11.01"/>
              </svg>
              Grounded
            </span>
          ) : (
            <span className="grounded-badge grounded-badge--partial">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
              </svg>
              Partially Grounded
            </span>
          )}
        </div>
      </div>

      {/* Main stats grid */}
      <div className="summary-stats">
        {/* Risk score gauge */}
        <div className="summary-gauge-container">
          <h3 className="summary-section-title">Overall Risk Score</h3>
          <RiskScoreGauge score={overall_risk_score || 0} />
        </div>

        {/* Key metrics */}
        <div className="summary-metrics">
          <h3 className="summary-section-title">Key Metrics</h3>
          <div className="metrics-grid">
            <StatCard
              label="Total Issues"
              value={total_issues}
              colorClass={total_issues > 5 ? 'stat-card--warning' : 'stat-card--neutral'}
              icon={
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10"/>
                  <line x1="12" y1="8" x2="12" y2="12"/>
                  <line x1="12" y1="16" x2="12.01" y2="16"/>
                </svg>
              }
            />
            <StatCard
              label="Critical"
              value={critical_count || 0}
              colorClass={critical_count > 0 ? 'stat-card--critical' : 'stat-card--neutral'}
              icon={
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/>
                  <line x1="12" y1="8" x2="12" y2="12"/>
                  <line x1="12" y1="16" x2="12.01" y2="16"/>
                </svg>
              }
            />
            <StatCard
              label="High Risk"
              value={high_risk_count}
              colorClass={high_risk_count > 0 ? 'stat-card--high' : 'stat-card--neutral'}
              icon={
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                  <line x1="12" y1="9" x2="12" y2="13"/>
                  <line x1="12" y1="17" x2="12.01" y2="17"/>
                </svg>
              }
            />
            <StatCard
              label="Analysis Time"
              value={`${processing_time?.toFixed(1)}s`}
              colorClass="stat-card--neutral"
              icon={
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10"/>
                  <polyline points="12 6 12 12 16 14"/>
                </svg>
              }
            />
          </div>

          {/* Document metadata */}
          <div className="doc-metadata">
            {document_length && (
              <div className="meta-item">
                <span className="meta-label">Document size</span>
                <span className="meta-value">{formatDocLength(document_length)}</span>
              </div>
            )}
            {chunks_indexed != null && (
              <div className="meta-item">
                <span className="meta-label">Chunks indexed</span>
                <span className="meta-value">{chunks_indexed}</span>
              </div>
            )}
          </div>
        </div>

        {/* Clause distribution */}
        {topClauseTypes.length > 0 && (
          <div className="summary-distribution">
            <h3 className="summary-section-title">Risk by Clause Type</h3>
            <div className="clause-distribution">
              {topClauseTypes.map(([type, count]) => (
                <div key={type} className="clause-dist-item">
                  <div className="clause-dist-header">
                    <span className="clause-dist-type">
                      {type.replace(/_/g, ' ')}
                    </span>
                    <span className="clause-dist-count">{count}</span>
                  </div>
                  <div className="clause-dist-bar-bg">
                    <div
                      className="clause-dist-bar-fill"
                      style={{
                        width: `${(count / total_issues) * 100}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Risk level legend */}
      {issues && issues.length > 0 && (
        <div className="risk-legend">
          {['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map((level) => {
            const count = issues.filter((i) => i.risk_level === level).length;
            if (count === 0) return null;
            return (
              <div key={level} className="legend-item">
                <RiskBadge level={level} />
                <span className="legend-count">{count} issue{count !== 1 ? 's' : ''}</span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export default RiskSummary;
