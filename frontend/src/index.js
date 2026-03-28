import React from 'react';
import ReactDOM from 'react-dom/client';
import './styles/App.css';
import App from './App';
import { reportWebVitals } from './reportWebVitals';

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

// Performance monitoring
function reportWebVitalsLocal(metric) {
  if (process.env.NODE_ENV === 'development') {
    console.log('[WebVitals]', metric.name, metric.value.toFixed(2));
  }
}

reportWebVitals(reportWebVitalsLocal);
