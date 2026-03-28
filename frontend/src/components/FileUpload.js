import React, { useCallback, useState } from 'react';
import { useDropzone } from 'react-dropzone';

const MAX_SIZE_BYTES = 50 * 1024 * 1024; // 50 MB

function formatFileSize(bytes) {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`;
}

function getFileIcon(filename) {
  if (!filename) return null;
  const ext = filename.split('.').pop().toLowerCase();
  if (ext === 'pdf') {
    return (
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
        <polyline points="14 2 14 8 20 8"/>
        <line x1="16" y1="13" x2="8" y2="13"/>
        <line x1="16" y1="17" x2="8" y2="17"/>
        <polyline points="10 9 9 9 8 9"/>
      </svg>
    );
  }
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
      <polyline points="14 2 14 8 20 8"/>
    </svg>
  );
}

function FileUpload({ onFileSelect, onAnalyze, selectedFile, analyzing }) {
  const [dragError, setDragError] = useState(null);

  const onDrop = useCallback(
    (acceptedFiles, rejectedFiles) => {
      setDragError(null);

      if (rejectedFiles.length > 0) {
        const rejection = rejectedFiles[0];
        if (rejection.errors.some((e) => e.code === 'file-too-large')) {
          setDragError(`File is too large. Maximum size is 50 MB.`);
        } else if (rejection.errors.some((e) => e.code === 'file-invalid-type')) {
          setDragError('Invalid file type. Please upload a PDF or DOCX document.');
        } else {
          setDragError('File rejected. Please try a different file.');
        }
        return;
      }

      if (acceptedFiles.length > 0) {
        const file = acceptedFiles[0];
        // Double-check extension
        const ext = file.name.split('.').pop().toLowerCase();
        if (!['pdf', 'docx'].includes(ext)) {
          setDragError('Only PDF and DOCX files are supported.');
          return;
        }
        onFileSelect(file);
      }
    },
    [onFileSelect]
  );

  const { getRootProps, getInputProps, isDragActive, isDragReject } = useDropzone({
    onDrop,
    accept: {
      'application/pdf': ['.pdf'],
      'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
    },
    maxSize: MAX_SIZE_BYTES,
    multiple: false,
    disabled: analyzing,
  });

  const handleRemoveFile = (e) => {
    e.stopPropagation();
    onFileSelect(null);
    setDragError(null);
  };

  const dropzoneClass = [
    'dropzone',
    isDragActive && !isDragReject ? 'dropzone--active' : '',
    isDragReject ? 'dropzone--reject' : '',
    selectedFile ? 'dropzone--has-file' : '',
    analyzing ? 'dropzone--disabled' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div className="file-upload-container">
      <div {...getRootProps({ className: dropzoneClass })}>
        <input {...getInputProps()} />

        {!selectedFile ? (
          /* Empty state */
          <div className="dropzone-content">
            <div className="dropzone-icon">
              {isDragActive ? (
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                  <polyline points="17 8 12 3 7 8"/>
                  <line x1="12" y1="3" x2="12" y2="15"/>
                </svg>
              ) : (
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                  <polyline points="14 2 14 8 20 8"/>
                  <line x1="12" y1="18" x2="12" y2="12"/>
                  <line x1="9" y1="15" x2="15" y2="15"/>
                </svg>
              )}
            </div>

            <div className="dropzone-text">
              {isDragReject ? (
                <p className="dropzone-main-text dropzone-main-text--error">
                  This file type is not supported
                </p>
              ) : isDragActive ? (
                <p className="dropzone-main-text dropzone-main-text--active">
                  Drop your contract here
                </p>
              ) : (
                <>
                  <p className="dropzone-main-text">
                    Drag &amp; drop your contract here
                  </p>
                  <p className="dropzone-sub-text">
                    or <span className="dropzone-browse-link">browse to upload</span>
                  </p>
                </>
              )}
            </div>

            <div className="dropzone-hints">
              <span className="hint-badge">PDF</span>
              <span className="hint-badge">DOCX</span>
              <span className="hint-separator">·</span>
              <span className="hint-text">Max 50 MB</span>
            </div>
          </div>
        ) : (
          /* File selected state */
          <div className="dropzone-file-selected">
            <div className="file-preview">
              <div className="file-icon-wrapper">
                {getFileIcon(selectedFile.name)}
              </div>
              <div className="file-info">
                <p className="file-name" title={selectedFile.name}>
                  {selectedFile.name}
                </p>
                <p className="file-meta">
                  {formatFileSize(selectedFile.size)}
                  {selectedFile.lastModified && (
                    <span> · Modified {new Date(selectedFile.lastModified).toLocaleDateString()}</span>
                  )}
                </p>
              </div>
              {!analyzing && (
                <button
                  className="file-remove-btn"
                  onClick={handleRemoveFile}
                  aria-label="Remove selected file"
                  title="Remove file"
                >
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <line x1="18" y1="6" x2="6" y2="18"/>
                    <line x1="6" y1="6" x2="18" y2="18"/>
                  </svg>
                </button>
              )}
            </div>

            {!analyzing && (
              <p className="file-change-hint">
                Click or drag to replace
              </p>
            )}
          </div>
        )}
      </div>

      {/* Drag error message */}
      {dragError && (
        <p className="file-upload-error" role="alert">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="10"/>
            <line x1="12" y1="8" x2="12" y2="12"/>
            <line x1="12" y1="16" x2="12.01" y2="16"/>
          </svg>
          {dragError}
        </p>
      )}

      {/* Analyze button */}
      <button
        className={`btn btn-primary btn-analyze ${
          !selectedFile || analyzing ? 'btn-disabled' : ''
        }`}
        onClick={onAnalyze}
        disabled={!selectedFile || analyzing}
        aria-busy={analyzing}
      >
        {analyzing ? (
          <>
            <span className="btn-spinner" aria-hidden="true"></span>
            Analyzing...
          </>
        ) : (
          <>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="11" cy="11" r="8"/>
              <path d="m21 21-4.35-4.35"/>
              <path d="M11 8v6M8 11h6" strokeLinecap="round"/>
            </svg>
            Analyze Contract
          </>
        )}
      </button>

      {/* Trust indicators */}
      <div className="trust-indicators">
        <div className="trust-item">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
          </svg>
          <span>Processed securely</span>
        </div>
        <div className="trust-item">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
          </svg>
          <span>AI-grounded analysis</span>
        </div>
        <div className="trust-item">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="10"/>
            <polyline points="12 6 12 12 16 14"/>
          </svg>
          <span>Results in ~30s</span>
        </div>
      </div>
    </div>
  );
}

export default FileUpload;
