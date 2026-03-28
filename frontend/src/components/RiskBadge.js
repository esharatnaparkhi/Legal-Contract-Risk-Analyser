import React from 'react';

const RISK_CONFIG = {
  CRITICAL: {
    label: 'Critical',
    className: 'risk-badge--critical',
    icon: (
      <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
        <polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/>
        <line x1="12" y1="8" x2="12" y2="12"/>
        <line x1="12" y1="16" x2="12.01" y2="16"/>
      </svg>
    ),
  },
  HIGH: {
    label: 'High',
    className: 'risk-badge--high',
    icon: (
      <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
        <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
        <line x1="12" y1="9" x2="12" y2="13"/>
        <line x1="12" y1="17" x2="12.01" y2="17"/>
      </svg>
    ),
  },
  MEDIUM: {
    label: 'Medium',
    className: 'risk-badge--medium',
    icon: (
      <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
        <circle cx="12" cy="12" r="10"/>
        <line x1="12" y1="8" x2="12" y2="12"/>
        <line x1="12" y1="16" x2="12.01" y2="16"/>
      </svg>
    ),
  },
  LOW: {
    label: 'Low',
    className: 'risk-badge--low',
    icon: (
      <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
        <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
        <polyline points="22 4 12 14.01 9 11.01"/>
      </svg>
    ),
  },
};

/**
 * RiskBadge - Color-coded risk level badge component
 *
 * Props:
 *   level (string): One of "LOW", "MEDIUM", "HIGH", "CRITICAL"
 *   showIcon (bool): Whether to show the icon (default: true)
 *   size (string): "sm", "md" (default), or "lg"
 */
function RiskBadge({ level, showIcon = true, size = 'md' }) {
  const config = RISK_CONFIG[level?.toUpperCase()] || RISK_CONFIG.LOW;

  const sizeClass = size === 'sm'
    ? 'risk-badge--sm'
    : size === 'lg'
    ? 'risk-badge--lg'
    : '';

  return (
    <span
      className={`risk-badge ${config.className} ${sizeClass}`}
      role="status"
      aria-label={`Risk level: ${config.label}`}
    >
      {showIcon && (
        <span className="risk-badge-icon" aria-hidden="true">
          {config.icon}
        </span>
      )}
      <span className="risk-badge-text">{config.label}</span>
    </span>
  );
}

export default RiskBadge;
