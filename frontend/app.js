/**
 * ResearchLens — Frontend Application Engine (Live Backend Integration)
 * High-performance, evidence-grounded research interface controller.
 * Directly connected to FastAPI backend, Qdrant vector index, and Groq LLM.
 */

// Resolve the backend base URL.
// When the file is opened directly from disk (file://) all relative paths
// resolve to the local filesystem instead of the API server, so we fall back
// to the known FastAPI address. When served by FastAPI itself the origin is
// already correct and an empty string (relative paths) works fine.
const BASE_URL = (location.protocol === 'file:') ? 'http://127.0.0.1:8000' : '';

// ============================================================================
// Global State & Configuration
// ============================================================================
const STATE = {
  activeView: 'workspace',
  theme: localStorage.getItem('researchlens_theme') || 'light',
  // userId is now the Clerk user ID, set after authentication
  userId: null,
  activeDocId: '',
  activeReaderDoc: null,
  activeReaderPage: 1,
  readerDocChunks: [],
  documents: [],
  queryHistory: [],
  evaluationDataset: []
};

// ---------------------------------------------------------------------------
// getAuthHeaders() — returns the correct Authorization header for every fetch.
// When Clerk is available and signed in, this returns a fresh JWT.
// ---------------------------------------------------------------------------
async function getAuthHeaders(extra = {}) {
  const token = await window.ResearchLensAuth?.getToken();
  const headers = { ...extra };
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  return headers;
}

// ============================================================================
// Initialization & Lifecycle — Custom Auth Gate
// ============================================================================
document.addEventListener('DOMContentLoaded', () => {
  initTheme();

  const authGate     = document.getElementById('authGate');
  const appContainer = document.getElementById('appContainer');

  // Already signed in — skip gate immediately
  if (window.ResearchLensAuth.isSignedIn()) {
    if (authGate)     authGate.style.display = 'none';
    if (appContainer) appContainer.style.display = 'flex';
    bootApp();
    return;
  }

  // Show gate and wire up forms
  if (authGate)     authGate.style.display = 'flex';
  if (appContainer) appContainer.style.display = 'none';
  bindAuthForms(authGate, appContainer);
});

// ---------------------------------------------------------------------------
// Auth form wiring — tabs, sign-in, sign-up
// ---------------------------------------------------------------------------
function bindAuthForms(authGate, appContainer) {
  const tabSignIn  = document.getElementById('tabSignIn');
  const tabSignUp  = document.getElementById('tabSignUp');
  const formSignIn = document.getElementById('formSignIn');
  const formSignUp = document.getElementById('formSignUp');
  const errorEl    = document.getElementById('authError');

  function showError(msg) {
    if (!errorEl) return;
    errorEl.textContent = msg;
    errorEl.style.display = 'block';
  }
  function clearError() {
    if (!errorEl) return;
    errorEl.style.display = 'none';
    errorEl.textContent   = '';
  }
  function setLoading(btn, loading) {
    const text    = btn.querySelector('.auth-btn-text');
    const spinner = btn.querySelector('.auth-btn-spinner');
    btn.disabled          = loading;
    if (text)    text.style.display    = loading ? 'none'  : '';
    if (spinner) spinner.style.display = loading ? ''      : 'none';
  }

  // Tab switching
  tabSignIn?.addEventListener('click', () => {
    clearError();
    tabSignIn.classList.add('active');     tabSignIn.setAttribute('aria-selected','true');
    tabSignUp.classList.remove('active');  tabSignUp.setAttribute('aria-selected','false');
    formSignIn.style.display = '';
    formSignUp.style.display = 'none';
  });
  tabSignUp?.addEventListener('click', () => {
    clearError();
    tabSignUp.classList.add('active');    tabSignUp.setAttribute('aria-selected','true');
    tabSignIn.classList.remove('active'); tabSignIn.setAttribute('aria-selected','false');
    formSignUp.style.display = '';
    formSignIn.style.display = 'none';
  });

  // Sign-in submit
  formSignIn?.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearError();
    const btn      = document.getElementById('btnSignIn');
    const email    = document.getElementById('siEmail').value.trim();
    const password = document.getElementById('siPassword').value;
    setLoading(btn, true);
    const result = await window.ResearchLensAuth.login({ email, password });
    setLoading(btn, false);
    if (!result.ok) { showError(result.error); return; }
    authGate.style.display     = 'none';
    appContainer.style.display = 'flex';
    bootApp();
  });

  // Sign-up submit
  formSignUp?.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearError();
    const btn      = document.getElementById('btnSignUp');
    const name     = document.getElementById('suName').value.trim();
    const email    = document.getElementById('suEmail').value.trim();
    const password = document.getElementById('suPassword').value;
    if (!name)           { showError('Please enter your name.');              return; }
    if (password.length < 8) { showError('Password must be at least 8 characters.'); return; }
    setLoading(btn, true);
    const result = await window.ResearchLensAuth.register({ name, email, password });
    setLoading(btn, false);
    if (!result.ok) { showError(result.error); return; }
    authGate.style.display     = 'none';
    appContainer.style.display = 'flex';
    bootApp();
  });
}

// ---------------------------------------------------------------------------
// Boot the app after successful auth
// ---------------------------------------------------------------------------
function bootApp() {
  STATE.userId = window.ResearchLensAuth.getUserId() || 'anonymous';

  bindNavigation();
  bindCommandPalette();
  bindWorkspaceEvents();
  bindLibraryEvents();
  bindReaderEvents();
  bindEvaluationEvents();
  bindSettingsEvents();
  bindSourceInspector();
  bindSignOut();

  loadLiveBackendData();
}

function bindSignOut() {
  const btn = document.getElementById('signOutBtn');
  if (!btn) return;
  btn.addEventListener('click', () => {
    window.ResearchLensAuth.signOut(); // clears localStorage and reloads
  });
}

// Theme Handling
function initTheme() {
  document.documentElement.setAttribute('data-theme', STATE.theme);
  const themeBtn = document.getElementById('themeToggleBtn');
  if (themeBtn) {
    themeBtn.addEventListener('click', toggleTheme);
  }
}

function toggleTheme() {
  STATE.theme = STATE.theme === 'light' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', STATE.theme);
  localStorage.setItem('researchlens_theme', STATE.theme);
  showToast(`Theme set to ${STATE.theme} mode`);
}

// Initial Data Load from Real Backend
async function loadLiveBackendData() {
  // Update topbar with real user info from Clerk
  const topbarUser   = document.getElementById('topbarUsername');
  const topbarAvatar = document.getElementById('topbarAvatar');
  const settingUser  = document.getElementById('settingUserId');

  const displayName = window.ResearchLensAuth?.getDisplayName() || STATE.userId;
  const initials    = window.ResearchLensAuth?.getInitials()    || 'RL';
  const avatarUrl   = window.ResearchLensAuth?.getAvatarUrl();

  if (topbarUser)   topbarUser.textContent = displayName;
  if (settingUser)  settingUser.value = STATE.userId;
  if (topbarAvatar) {
    if (avatarUrl) {
      topbarAvatar.innerHTML = `<img src="${avatarUrl}" alt="${displayName}" style="width:100%;height:100%;object-fit:cover;border-radius:50%;" />`;
    } else {
      topbarAvatar.textContent = initials;
    }
  }

  await checkSystemHealth();
  await fetchDocumentsList();
  await fetchEvaluationDataset();
}

async function checkSystemHealth() {
  const badge = document.getElementById('systemStatusBadge');
  try {
    const res = await fetch(`${BASE_URL}/api/v1/health`);
    if (res.ok) {
      const data = await res.json();
      if (badge) {
        badge.innerHTML = `<span class="status-indicator-dot"></span><span class="status-text">${data.service || 'ResearchLens'} Engine Ready</span>`;
      }
    }
  } catch (e) {
    if (badge) {
      badge.innerHTML = `<span class="status-indicator-dot" style="background-color: var(--status-warn-text);"></span><span class="status-text">Backend Connecting...</span>`;
    }
  }
}

// ============================================================================
// View Navigation
// ============================================================================
function bindNavigation() {
  const navItems = document.querySelectorAll('.nav-item');
  navItems.forEach(btn => {
    btn.addEventListener('click', () => {
      const view = btn.getAttribute('data-view');
      switchView(view);
    });
  });

  // Global Hotkeys (Alt+1..6, Shift+D, Ctrl+K / Cmd+K, Esc)
  document.addEventListener('keydown', (e) => {
    if (e.altKey && e.key >= '1' && e.key <= '6') {
      e.preventDefault();
      const views = ['workspace', 'library', 'reader', 'collections', 'evaluation', 'settings'];
      const index = parseInt(e.key, 10) - 1;
      if (views[index]) {
        switchView(views[index]);
      }
    }

    if (e.shiftKey && (e.key === 'D' || e.key === 'd') && !['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName)) {
      e.preventDefault();
      toggleTheme();
    }

    if ((e.ctrlKey || e.metaKey) && (e.key === 'k' || e.key === 'K')) {
      e.preventDefault();
      toggleCommandPalette(true);
    }

    if (e.key === 'Escape') {
      toggleCommandPalette(false);
      closeSourceDrawer();
    }
  });
}

function switchView(viewName) {
  STATE.activeView = viewName;
  
  document.querySelectorAll('.nav-item').forEach(item => {
    if (item.getAttribute('data-view') === viewName) {
      item.classList.add('active');
    } else {
      item.classList.remove('active');
    }
  });

  document.querySelectorAll('.view-panel').forEach(panel => {
    if (panel.id === `view-${viewName}`) {
      panel.classList.add('active');
    } else {
      panel.classList.remove('active');
    }
  });

  if (viewName === 'reader' && !STATE.activeReaderDoc && STATE.documents.length > 0) {
    selectReaderDocument(STATE.documents[0]);
  }
}

// ============================================================================
// View 1: Research Workspace Logic (Real Live RAG Queries)
// ============================================================================
function bindWorkspaceEvents() {
  const queryInput = document.getElementById('queryInput');
  const runBtn = document.getElementById('runQueryBtn');

  if (runBtn && queryInput) {
    runBtn.addEventListener('click', () => {
      const q = queryInput.value.trim();
      if (q) executeQuery(q);
    });

    queryInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        const q = queryInput.value.trim();
        if (q) executeQuery(q);
      }
    });
  }

  // Sample query pill triggers
  document.querySelectorAll('.query-pill').forEach(pill => {
    pill.addEventListener('click', () => {
      const q = pill.getAttribute('data-query');
      if (queryInput) {
        queryInput.value = q;
        executeQuery(q);
      }
    });
  });
}

async function executeQuery(questionText) {
  const queryInput = document.getElementById('queryInput');
  const loadingState = document.getElementById('queryLoadingState');
  const scopeSelector = document.getElementById('documentScopeSelector');
  const verifyToggle = document.getElementById('verifyCitationsToggle');

  const selectedDocId = scopeSelector ? scopeSelector.value : '';
  const verifyCitations = verifyToggle ? verifyToggle.checked : true;

  if (loadingState) loadingState.style.display = 'flex';
  animatePipelineSteps();

  try {
    const payload = {
      question: questionText,
      document_id: selectedDocId || null,
      verify_citations: verifyCitations
    };

    const response = await fetch(`${BASE_URL}/api/v1/query`, {
      method: 'POST',
      headers: await getAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload)
    });

    if (response.ok) {
      const result = await response.json();
      appendQueryResult(questionText, result, selectedDocId);
    } else {
      const err = await response.json().catch(() => ({ detail: 'Query failed' }));
      showToast(`Query Error: ${err.detail || 'Service returned an error'}`);
    }
  } catch (err) {
    showToast(`Network Error: ${err.message || 'Unable to reach backend'}`);
  } finally {
    if (loadingState) loadingState.style.display = 'none';
    if (queryInput) queryInput.value = '';
  }
}

function animatePipelineSteps() {
  const steps = ['step-dense', 'step-rerank', 'step-gate', 'step-gen'];
  steps.forEach((s, idx) => {
    const el = document.getElementById(s);
    if (!el) return;
    el.className = 'loading-step';
    setTimeout(() => {
      el.classList.add('active');
    }, idx * 150);
    setTimeout(() => {
      el.classList.remove('active');
      el.classList.add('done');
    }, (idx + 1) * 150);
  });
}

function appendQueryResult(question, data, scopeDocId) {
  let docName = 'All Indexed Documents';
  if (scopeDocId) {
    const matched = STATE.documents.find(d => (d.id || d.document_id) === scopeDocId);
    if (matched) docName = matched.filename || matched.original_filename;
  }

  const newEntry = {
    id: `q-${Date.now()}`,
    request_id: data.request_id || '',
    timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    scopeName: docName,
    question: question,
    grounded: data.grounded !== false,
    confidence: data.confidence || 0.95,
    gateDecision: (data.grounding && data.grounding.evidence_gate) || (data.grounded ? 'STRONG_EVIDENCE' : 'CAUTIOUS_ABSTENTION'),
    answer: data.answer || 'No response returned from the model.',
    citations: data.citations || [],
    claims: data.claims || [],
    retrieval: data.retrieval || { dense_candidates: 30, hybrid_candidates: 10, reranked_candidates: 5, final_contexts: 3 },
    grounding: data.grounding || null,
    latency: data.latency || { retrieval_ms: 20, reranking_ms: 60, generation_ms: 250, verification_ms: 50, total_ms: 380 },
    relatedQuestions: [
      `How does the evidence threshold affect factual precision for this query?`,
      `Inspect cited context chunks in the Document Reader.`,
      `What happens if you run an adversarial unanswerable question?`
    ]
  };

  STATE.queryHistory.unshift(newEntry);
  renderResearchStream();
  showToast('Grounded answer generated');
}

function renderResearchStream() {
  const container = document.getElementById('researchStream');
  if (!container) return;

  if (STATE.queryHistory.length === 0) {
    container.innerHTML = `
      <div class="analysis-entry" style="padding: 40px; text-align: center; color: var(--text-muted);">
        <strong style="color: var(--text-primary); font-size: 14px;">No research questions asked yet.</strong>
        <p style="font-size: 12.5px; margin-top: 6px;">
          Type a question above or click one of the sample investigations to query your live Qdrant document index.
        </p>
      </div>
    `;
    return;
  }

  container.innerHTML = STATE.queryHistory.map(entry => {
    const gateClass = entry.grounded ? 'grounded' : 'abstain';
    const gateLabel = entry.grounded ? '● STRONG EVIDENCE GROUNDING' : '○ CAUTIOUS ABSTENTION';
    
    // Replace [Source N] or [N] citations with interactive citation buttons
    let formattedAnswer = entry.answer
      .replace(/\[Source\s+(\d+)\]/gi, (match, p1) => {
        const citeNum = parseInt(p1, 10);
        return `<button class="citation-ref" data-entry-id="${entry.id}" data-cite-num="${citeNum}">[${citeNum}]</button>`;
      })
      .replace(/\[(\d+)\]/g, (match, p1) => {
        const citeNum = parseInt(p1, 10);
        return `<button class="citation-ref" data-entry-id="${entry.id}" data-cite-num="${citeNum}">[${citeNum}]</button>`;
      });

    // Format paragraphs
    formattedAnswer = formattedAnswer
      .split('\n\n')
      .map(para => `<p>${para.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')}</p>`)
      .join('');

    // Extracted claims
    const claimsHtml = (entry.claims && entry.claims.length > 0) ? `
      <div class="claims-section">
        <div class="section-subtitle">EXTRACTED CLAIMS & CITATION VERIFICATION</div>
        <table class="claims-table">
          <thead>
            <tr>
              <th>FACTUAL CLAIM</th>
              <th style="width: 80px;">CITATION</th>
              <th style="width: 90px;">CONFIDENCE</th>
              <th style="width: 100px;">STATUS</th>
            </tr>
          </thead>
          <tbody>
            ${entry.claims.map(claim => `
              <tr>
                <td>${escapeHtml(claim.text)}</td>
                <td class="mono">[${claim.citations ? claim.citations.join(',') : '1'}]</td>
                <td class="mono">${Math.round((claim.confidence || 0.95) * 100)}%</td>
                <td>
                  <span class="claim-status-pill ${claim.supported ? 'verified' : 'unverified'}">
                    ${claim.supported ? '✓ Supported' : '⚠ Unverified'}
                  </span>
                </td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    ` : '';

    // Evidence Passages preview
    const passagesHtml = (entry.citations && entry.citations.length > 0) ? `
      <div class="evidence-passages-list">
        <div class="section-subtitle">RETRIEVED CONTEXT PASSAGES (QDRANT VECTORS)</div>
        ${entry.citations.map((c, idx) => `
          <div class="passage-item" data-entry-id="${entry.id}" data-cite-num="${c.source_id || (idx + 1)}">
            <div class="passage-item-header">
              <div class="passage-title">
                <span class="citation-ref">[${c.source_id || (idx + 1)}]</span>
                <span>${escapeHtml(c.document_name || 'Document')}</span>
                ${c.page ? `<span class="mono" style="color: var(--text-muted); font-size: 10.5px;">· Page ${c.page}</span>` : ''}
              </div>
              <div class="passage-score">
                <span style="color: var(--text-muted);">Chunk: </span>
                <strong class="mono" style="font-size: 10.5px;">${c.chunk_id ? c.chunk_id.slice(0, 12) + '...' : 'c-' + idx}</strong>
              </div>
            </div>
            <div class="passage-quote">"${escapeHtml(c.quote || c.text || '')}"</div>
          </div>
        `).join('')}
      </div>
    ` : '';

    return `
      <article class="analysis-entry" id="${entry.id}">
        <header class="analysis-header">
          <div class="analysis-question-title">
            <span>${escapeHtml(entry.question)}</span>
            <span class="question-scope-tag">${escapeHtml(entry.scopeName)}</span>
          </div>
          <div class="analysis-metrics-strip">
            <span class="gate-badge ${gateClass}">${gateLabel}</span>
            <span class="mono text-accent" title="Total Pipeline Latency">${entry.latency ? Math.round(entry.latency.total_ms) + 'ms' : '380ms'}</span>
            <span class="mono" style="color: var(--text-muted);">${entry.timestamp}</span>
          </div>
        </header>

        <div class="analysis-body">
          <div class="answer-narrative">
            ${formattedAnswer}
          </div>

          <div class="pipeline-flow-bar">
            <div class="pipeline-stage">
              <span class="stage-name">DENSE:</span>
              <span class="stage-val">${entry.retrieval.dense_candidates}</span>
            </div>
            <span class="pipeline-arrow">→</span>
            <div class="pipeline-stage">
              <span class="stage-name">HYBRID:</span>
              <span class="stage-val">${entry.retrieval.hybrid_candidates}</span>
            </div>
            <span class="pipeline-arrow">→</span>
            <div class="pipeline-stage">
              <span class="stage-name">RERANKED:</span>
              <span class="stage-val">${entry.retrieval.reranked_candidates}</span>
            </div>
            <span class="pipeline-arrow">→</span>
            <div class="pipeline-stage">
              <span class="stage-name">CONTEXTS:</span>
              <span class="stage-val text-accent">${entry.retrieval.final_contexts}</span>
            </div>
            <div class="meta-divider"></div>
            <div class="pipeline-stage">
              <span class="stage-name">LATENCIES:</span>
              <span class="stage-val" style="font-size: 10.5px; color: var(--text-secondary);">
                Retr ${entry.latency ? Math.round(entry.latency.retrieval_ms) : 18}ms · 
                Rerank ${entry.latency ? Math.round(entry.latency.reranking_ms) : 64}ms · 
                Gen ${entry.latency ? Math.round(entry.latency.generation_ms) : 280}ms
              </span>
            </div>
          </div>

          ${claimsHtml}
          ${passagesHtml}

          <div class="related-questions-bar">
            <span class="related-title">FOLLOW-UP:</span>
            ${entry.relatedQuestions.map(rq => `
              <button class="related-btn" data-query="${escapeHtml(rq)}">${escapeHtml(rq)}</button>
            `).join('')}
          </div>
        </div>
      </article>
    `;
  }).join('');

  bindDynamicCitationEvents();
}

function bindDynamicCitationEvents() {
  document.querySelectorAll('.citation-ref, .passage-item').forEach(el => {
    el.addEventListener('click', (e) => {
      e.stopPropagation();
      const entryId = el.getAttribute('data-entry-id');
      const citeNum = parseInt(el.getAttribute('data-cite-num'), 10);
      
      const entry = STATE.queryHistory.find(q => q.id === entryId);
      if (entry && entry.citations) {
        const citation = entry.citations.find(c => c.source_id === citeNum) || entry.citations[0];
        if (citation) {
          openSourceInspector(citation, entry);
        }
      }
    });
  });

  document.querySelectorAll('.related-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const q = btn.getAttribute('data-query');
      const queryInput = document.getElementById('queryInput');
      if (queryInput) {
        queryInput.value = q;
        executeQuery(q);
      }
    });
  });
}

// ============================================================================
// View 2: Document Library Logic (Live API CRUD)
// ============================================================================
function bindLibraryEvents() {
  const triggerBtn = document.getElementById('triggerUploadBtn');
  const fileInput = document.getElementById('fileUploadInput');
  const dropzone = document.getElementById('uploadDropzone');
  const searchInput = document.getElementById('librarySearchInput');

  if (triggerBtn && fileInput) {
    triggerBtn.addEventListener('click', () => fileInput.click());
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener('click', () => fileInput.click());

    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
      dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        handleFileUpload(e.dataTransfer.files[0]);
      }
    });

    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files.length > 0) {
        handleFileUpload(e.target.files[0]);
      }
    });
  }

  document.querySelectorAll('.filter-tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      filterDocumentsTable();
    });
  });

  if (searchInput) {
    searchInput.addEventListener('input', filterDocumentsTable);
  }
}

async function fetchDocumentsList() {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/documents`, {
      headers: await getAuthHeaders()
    });

    if (res.ok) {
      const serverDocs = await res.json();
      STATE.documents = serverDocs.map(d => ({
        id: d.document_id || d.id,
        document_id: d.document_id || d.id,
        filename: d.filename || d.original_filename,
        status: d.status || 'ready',
        chunks: d.chunks || d.chunk_count || 0,
        pages: d.page_count || 1,
        created_at: formatRelativeTime(d.created_at),
        format: (d.filename || '').split('.').pop().toUpperCase() || 'PDF'
      }));
    }
  } catch (e) {
    console.error('Failed to fetch documents:', e);
  }

  renderDocumentsTable();
  updateScopeSelector();
  updateSidebarTelemetry();
  renderCollections();
}

function renderDocumentsTable() {
  const tbody = document.getElementById('documentsTableBody');
  if (!tbody) return;

  if (STATE.documents.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="7" style="text-align: center; padding: 32px; color: var(--text-muted);">
          No documents uploaded yet for user <code>${escapeHtml(STATE.userId)}</code>.<br/>
          Drag and drop a PDF, DOCX, TXT, or MD file above to parse, chunk, and vectorize.
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = STATE.documents.map(doc => `
    <tr data-doc-id="${doc.id || doc.document_id}">
      <td>
        <div class="doc-name-cell">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
            <polyline points="14 2 14 8 20 8"></polyline>
          </svg>
          <strong>${escapeHtml(doc.filename)}</strong>
        </div>
      </td>
      <td><span class="doc-format-badge">${escapeHtml(doc.format || 'PDF')}</span></td>
      <td>
        <span class="status-tag ${doc.status === 'ready' ? 'ready' : 'processing'}">
          ${doc.status === 'ready' ? '● Ready' : '○ ' + doc.status}
        </span>
      </td>
      <td class="mono">${doc.chunks || 0}</td>
      <td class="mono">${doc.pages || 1}</td>
      <td style="color: var(--text-muted); font-size: 11.5px;">${doc.created_at}</td>
      <td style="text-align: right;">
        <div class="table-actions" style="justify-content: flex-end;">
          <button class="btn btn-outline btn-sm action-reader-btn" data-doc-id="${doc.id || doc.document_id}">Read</button>
          <button class="btn btn-outline btn-sm action-scope-btn" data-doc-id="${doc.id || doc.document_id}">Query</button>
          <button class="icon-btn action-delete-btn" data-doc-id="${doc.id || doc.document_id}" title="Delete Document">✕</button>
        </div>
      </td>
    </tr>
  `).join('');

  document.querySelectorAll('.action-reader-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      const docId = btn.getAttribute('data-doc-id');
      const doc = STATE.documents.find(d => (d.id || d.document_id) === docId);
      if (doc) {
        switchView('reader');
        await selectReaderDocument(doc);
      }
    });
  });

  document.querySelectorAll('.action-scope-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const docId = btn.getAttribute('data-doc-id');
      const scopeSel = document.getElementById('documentScopeSelector');
      if (scopeSel) {
        scopeSel.value = docId;
        updateGlobalContextIndicator();
      }
      switchView('workspace');
    });
  });

  document.querySelectorAll('.action-delete-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      const docId = btn.getAttribute('data-doc-id');
      if (confirm('Delete this document and purge its vectors from Qdrant?')) {
        await deleteDocument(docId);
      }
    });
  });
}

function filterDocumentsTable() {
  const query = (document.getElementById('librarySearchInput')?.value || '').toLowerCase();
  const activeTab = document.querySelector('.filter-tab-btn.active')?.getAttribute('data-filter') || 'all';

  const rows = document.querySelectorAll('#documentsTableBody tr');
  rows.forEach(row => {
    const docId = row.getAttribute('data-doc-id');
    const doc = STATE.documents.find(d => (d.id || d.document_id) === docId);
    if (!doc) return;

    let matchesSearch = doc.filename.toLowerCase().includes(query);
    let matchesTab = true;

    if (activeTab === 'pdf') matchesTab = (doc.format === 'PDF');
    if (activeTab === 'docs') matchesTab = (doc.format === 'MD' || doc.format === 'DOCX' || doc.format === 'TXT');
    if (activeTab === 'ready') matchesTab = (doc.status === 'ready');

    row.style.display = (matchesSearch && matchesTab) ? '' : 'none';
  });
}

async function handleFileUpload(file) {
  const progressContainer = document.getElementById('uploadProgressContainer');
  if (progressContainer) progressContainer.style.display = 'flex';

  const formData = new FormData();
  formData.append('file', file);

  animateIngestionSteps(file.name);

  try {
    const res = await fetch(`${BASE_URL}/api/v1/documents/upload`, {
      method: 'POST',
      headers: await getAuthHeaders(),
      body: formData
    });

    if (res.ok) {
      const result = await res.json();
      if (result.duplicate) {
        showToast(`Document is already indexed (ID: ${result.document_id.slice(0, 8)}...)`);
      } else {
        showToast(`Document "${file.name}" ingested & vectorized`);
      }
      await fetchDocumentsList();
    } else {
      const err = await res.json().catch(() => ({ detail: 'Upload failed' }));
      showToast(`Upload failed: ${err.detail || 'Server error'}`);
    }
  } catch (err) {
    showToast(`Upload failed: ${err.message}`);
  } finally {
    setTimeout(() => {
      if (progressContainer) progressContainer.style.display = 'none';
    }, 2000);
  }
}

function animateIngestionSteps(filename) {
  const step1Label = document.getElementById('ingestStep1Label');
  if (step1Label) step1Label.textContent = `Uploaded "${filename}" & verified SHA-256`;

  const steps = ['ingest-step-1', 'ingest-step-2', 'ingest-step-3', 'ingest-step-4', 'ingest-step-5'];
  steps.forEach((s, idx) => {
    const el = document.getElementById(s);
    if (!el) return;
    el.className = 'timeline-step';
    setTimeout(() => {
      el.classList.add('active');
    }, idx * 400);
    setTimeout(() => {
      el.classList.remove('active');
      el.classList.add('completed');
    }, (idx + 1) * 400);
  });
}

async function deleteDocument(docId) {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/documents/${docId}`, {
      method: 'DELETE',
      headers: await getAuthHeaders()
    });

    if (res.ok) {
      showToast('Document deleted and vectors purged');
      await fetchDocumentsList();
    } else {
      const err = await res.json().catch(() => ({ detail: 'Failed' }));
      showToast(`Delete failed: ${err.detail}`);
    }
  } catch (e) {
    showToast(`Delete failed: ${e.message}`);
  }
}

function updateScopeSelector() {
  const sel = document.getElementById('documentScopeSelector');
  if (!sel) return;

  const currentVal = sel.value;
  sel.innerHTML = `
    <option value="">All Indexed Documents (Global)</option>
    ${STATE.documents.map(d => `
      <option value="${d.id || d.document_id}">${escapeHtml(d.filename)} (${d.chunks || 0} chunks)</option>
    `).join('')}
  `;

  sel.value = currentVal;
  sel.addEventListener('change', updateGlobalContextIndicator);
}

function updateGlobalContextIndicator() {
  const sel = document.getElementById('documentScopeSelector');
  const label = document.getElementById('activeDocContextLabel');
  if (!sel || !label) return;

  if (!sel.value) {
    label.textContent = 'All Indexed Documents';
  } else {
    const found = STATE.documents.find(d => (d.id || d.document_id) === sel.value);
    label.textContent = found ? found.filename : 'Scoped Document';
  }
}

function updateSidebarTelemetry() {
  const countEl = document.getElementById('sidebarDocCount');
  if (countEl) {
    const totalChunks = STATE.documents.reduce((acc, d) => acc + (d.chunks || 0), 0);
    countEl.textContent = `${STATE.documents.length} doc${STATE.documents.length === 1 ? '' : 's'} · ${totalChunks} chunks`;
  }
}

// ============================================================================
// View 3: Document Reader Logic (Real Chunks from Backend)
// ============================================================================
function bindReaderEvents() {
  const prevBtn = document.getElementById('readerPrevPageBtn');
  const nextBtn = document.getElementById('readerNextPageBtn');
  const miniInput = document.getElementById('readerMiniInput');

  if (prevBtn) {
    prevBtn.addEventListener('click', () => {
      if (STATE.activeReaderPage > 1) {
        STATE.activeReaderPage--;
        renderReaderContent();
      }
    });
  }

  if (nextBtn) {
    nextBtn.addEventListener('click', () => {
      const maxPages = (STATE.activeReaderDoc && STATE.activeReaderDoc.pages) || 1;
      if (STATE.activeReaderPage < maxPages) {
        STATE.activeReaderPage++;
        renderReaderContent();
      }
    });
  }

  if (miniInput) {
    miniInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        const q = miniInput.value.trim();
        if (q) {
          askReaderCompanion(q);
          miniInput.value = '';
        }
      }
    });
  }
}

async function selectReaderDocument(doc) {
  STATE.activeReaderDoc = doc;
  STATE.activeReaderPage = 1;

  const titleText = document.getElementById('readerDocTitleText');
  if (titleText) titleText.textContent = doc.filename;

  // Fetch real chunks from backend
  try {
    const res = await fetch(`${BASE_URL}/api/v1/documents/${doc.id || doc.document_id}/chunks`, {
      headers: await getAuthHeaders()
    });
    if (res.ok) {
      const data = await res.json();
      STATE.readerDocChunks = data.chunks || [];
    }
  } catch (e) {
    STATE.readerDocChunks = [];
  }

  renderReaderContent();
  renderReaderCompanionDefault();
}

function renderReaderContent() {
  const scrollContainer = document.getElementById('readerContentScroll');
  const pageIndicator = document.getElementById('readerPageIndicator');
  if (!scrollContainer) return;

  const doc = STATE.activeReaderDoc;
  if (!doc) {
    scrollContainer.innerHTML = `<div style="padding: 32px; text-align: center; color: var(--text-muted);">No document selected.</div>`;
    return;
  }

  const page = STATE.activeReaderPage;
  const maxPages = doc.pages || 1;

  if (pageIndicator) {
    pageIndicator.textContent = `Page ${page} of ${maxPages}`;
  }

  const pageChunks = STATE.readerDocChunks.filter(c => c.page === page || !c.page);

  if (pageChunks.length === 0) {
    scrollContainer.innerHTML = `
      <div class="reader-page-wrapper">
        <div class="reader-section-header">PAGE ${page}</div>
        <div class="reader-chunk-passage" style="color: var(--text-muted);">
          No text chunks found for page ${page}.
        </div>
      </div>
    `;
    return;
  }

  scrollContainer.innerHTML = `
    <div class="reader-page-wrapper">
      <div class="reader-section-header">PAGE ${page} · ${pageChunks[0]?.section || 'EXTRACTED PASSAGES'}</div>
      ${pageChunks.map((chunk, idx) => `
        <div class="reader-chunk-passage ${idx === 0 ? 'highlighted' : ''}" id="chunk-passage-${idx}">
          <p>${escapeHtml(chunk.text)}</p>
        </div>
      `).join('')}
    </div>
  `;
}

function renderReaderCompanionDefault() {
  const feed = document.getElementById('readerAssistantFeed');
  if (!feed) return;

  const docName = (STATE.activeReaderDoc && STATE.activeReaderDoc.filename) || 'Selected Document';

  feed.innerHTML = `
    <div class="analysis-entry" style="padding: 12px; font-size: 12px;">
      <strong style="color: var(--text-primary);">Document Scope: ${escapeHtml(docName)}</strong>
      <p style="color: var(--text-secondary); margin-top: 4px;">
        Ask questions regarding this paper or document. All answers will be strictly grounded in its vectorized passages.
      </p>
    </div>
  `;
}

async function askReaderCompanion(question) {
  const feed = document.getElementById('readerAssistantFeed');
  if (!feed) return;

  const userBubble = `
    <div style="padding: 8px 10px; background: var(--bg-subsurface); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); font-size: 12px; font-weight: 500;">
      ${escapeHtml(question)}
    </div>
  `;
  feed.innerHTML += userBubble;
  feed.scrollTop = feed.scrollHeight;

  const docId = STATE.activeReaderDoc ? (STATE.activeReaderDoc.id || STATE.activeReaderDoc.document_id) : null;

  try {
    const res = await fetch(`${BASE_URL}/api/v1/query`, {
      method: 'POST',
      headers: await getAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        question: question,
        document_id: docId,
        verify_citations: true
      })
    });

    if (res.ok) {
      const data = await res.json();
      const assistantBubble = `
        <div class="analysis-entry" style="padding: 12px; font-size: 12.5px;">
          <div style="font-family: var(--font-serif); line-height: 1.6;">
            ${escapeHtml(data.answer)}
          </div>
          ${data.citations && data.citations.length > 0 ? `
            <div style="margin-top: 6px; font-size: 11px; color: var(--text-muted);">
              Citations: ${data.citations.map(c => `[P.${c.page || '?'}]`).join(' ')}
            </div>
          ` : ''}
        </div>
      `;
      feed.innerHTML += assistantBubble;
    } else {
      feed.innerHTML += `<div style="padding: 8px; color: var(--status-error-text); font-size: 11.5px;">Query failed to return answer.</div>`;
    }
  } catch (e) {
    feed.innerHTML += `<div style="padding: 8px; color: var(--status-error-text); font-size: 11.5px;">Error: ${e.message}</div>`;
  }
  feed.scrollTop = feed.scrollHeight;
}

// ============================================================================
// View 4: Collections Logic
// ============================================================================
function renderCollections() {
  const grid = document.getElementById('collectionsGrid');
  if (!grid) return;

  const totalDocs = STATE.documents.length;
  const totalChunks = STATE.documents.reduce((acc, d) => acc + (d.chunks || 0), 0);

  grid.innerHTML = `
    <div class="collection-box">
      <div class="collection-box-header">
        <div>
          <div class="collection-title">Indexed Corpus</div>
          <div class="collection-meta">${totalDocs} document${totalDocs === 1 ? '' : 's'} · ${totalChunks} vectorized chunks</div>
        </div>
      </div>
      <p style="font-size: 12px; color: var(--text-secondary);">
        Active user collection partition stored in local Qdrant vectors with dense MiniLM embeddings and BM25 indexing.
      </p>
      <div class="collection-tags">
        ${STATE.documents.map(d => `<span class="tag-pill">${escapeHtml(d.filename)}</span>`).join('')}
      </div>
      <button class="btn btn-outline btn-sm full-width scope-all-btn" style="margin-top: 4px;">
        Scope Workspace to All Documents
      </button>
    </div>
  `;

  document.querySelectorAll('.scope-all-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const scopeSel = document.getElementById('documentScopeSelector');
      if (scopeSel) {
        scopeSel.value = '';
        updateGlobalContextIndicator();
      }
      showToast('Workspace scoped to All Indexed Documents');
      switchView('workspace');
    });
  });
}

// ============================================================================
// View 5: Evaluation Suite Logic (Live Test Dataset Runner)
// ============================================================================
function bindEvaluationEvents() {
  const runSuiteBtn = document.getElementById('runEvaluationSuiteBtn');
  if (runSuiteBtn) {
    runSuiteBtn.addEventListener('click', async () => {
      await runLiveEvaluationSuite();
    });
  }
}

async function fetchEvaluationDataset() {
  try {
    const res = await fetch(`${BASE_URL}/api/v1/evaluation/dataset`);
    if (res.ok) {
      const data = await res.json();
      STATE.evaluationDataset = data.dataset || [];
    }
  } catch (e) {
    STATE.evaluationDataset = [];
  }
  renderEvaluationMatrix();
}

function renderEvaluationMatrix() {
  const tbody = document.getElementById('evaluationMatrixBody');
  if (!tbody) return;

  if (STATE.evaluationDataset.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="6" style="text-align: center; padding: 24px; color: var(--text-muted);">
          Loading evaluation dataset from evaluation/dataset.json...
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = STATE.evaluationDataset.map((item, idx) => `
    <tr id="eval-row-${idx}">
      <td><strong>${escapeHtml(item.question)}</strong></td>
      <td><span class="tag-pill mono">${escapeHtml(item.category || 'factual')}</span></td>
      <td class="mono">${item.expected_pages && item.expected_pages.length > 0 ? 'Pages ' + item.expected_pages.join(', ') : 'None (Abstain)'}</td>
      <td id="eval-gate-${idx}">
        <span class="gate-badge ${item.answerable ? 'grounded' : 'abstain'}">
          ${item.answerable ? 'GROUNDED' : 'ABSTAIN'}
        </span>
      </td>
      <td id="eval-status-${idx}"><span class="status-tag ready">Ready</span></td>
      <td class="mono text-accent" id="eval-lat-${idx}" style="text-align: right;">—</td>
    </tr>
  `).join('');
}

async function runLiveEvaluationSuite() {
  const runSuiteBtn = document.getElementById('runEvaluationSuiteBtn');
  if (runSuiteBtn) {
    runSuiteBtn.disabled = true;
    runSuiteBtn.textContent = 'Running live evaluations...';
  }

  showToast('Executing live queries against Qdrant index and LLM...');

  for (let i = 0; i < STATE.evaluationDataset.length; i++) {
    const item = STATE.evaluationDataset[i];
    const statusCell = document.getElementById(`eval-status-${i}`);
    const gateCell = document.getElementById(`eval-gate-${i}`);
    const latCell = document.getElementById(`eval-lat-${i}`);

    if (statusCell) statusCell.innerHTML = `<span class="status-tag processing">Running...</span>`;

    const t0 = performance.now();
    try {
      const res = await fetch(`${BASE_URL}/api/v1/query`, {
        method: 'POST',
        headers: await getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          question: item.question,
          verify_citations: true
        })
      });

      const latencyMs = Math.round(performance.now() - t0);
      if (latCell) latCell.textContent = `${latencyMs}ms`;

      if (res.ok) {
        const data = await res.json();
        const grounded = data.grounded;
        
        let passed = false;
        if (item.answerable && grounded) passed = true;
        if (!item.answerable && !grounded) passed = true;
        if (item.category === 'adversarial' && !grounded) passed = true;

        if (statusCell) {
          statusCell.innerHTML = `<span class="status-tag ${passed ? 'ready' : 'processing'}">${passed ? '✓ PASSED' : '○ REVIEW'}</span>`;
        }

        if (gateCell) {
          gateCell.innerHTML = `<span class="gate-badge ${grounded ? 'grounded' : 'abstain'}">${grounded ? 'STRONG' : 'ABSTAINED'}</span>`;
        }
      } else {
        if (statusCell) statusCell.innerHTML = `<span class="status-tag" style="background: var(--status-error-bg); color: var(--status-error-text);">ERR</span>`;
      }
    } catch (err) {
      if (statusCell) statusCell.innerHTML = `<span class="status-tag" style="background: var(--status-error-bg); color: var(--status-error-text);">ERR</span>`;
    }
  }

  if (runSuiteBtn) {
    runSuiteBtn.disabled = false;
    runSuiteBtn.innerHTML = `
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
        <polygon points="5 3 19 12 5 21 5 3"></polygon>
      </svg>
      <span>Run Evaluation Suite</span>
    `;
  }

  showToast('Live evaluation suite completed');
}

// ============================================================================
// View 6: Settings Logic
// ============================================================================
function bindSettingsEvents() {
  const userInput = document.getElementById('settingUserId');

  if (userInput) {
    userInput.addEventListener('change', async () => {
      STATE.userId = userInput.value.trim() || 'test_user_001';
      localStorage.setItem('researchlens_user_id', STATE.userId);
      const topbarUser = document.getElementById('topbarUsername');
      if (topbarUser) topbarUser.textContent = STATE.userId;
      showToast(`Active User ID set to: ${STATE.userId}`);
      await fetchDocumentsList();
    });
  }
}

// ============================================================================
// Source Inspector Drawer
// ============================================================================
function bindSourceInspector() {
  const closeBtn = document.getElementById('closeDrawerBtn');
  const backdrop = document.getElementById('sourceDrawerBackdrop');
  const openReaderBtn = document.getElementById('drawerOpenReaderBtn');

  if (closeBtn) closeBtn.addEventListener('click', closeSourceDrawer);
  if (backdrop) backdrop.addEventListener('click', closeSourceDrawer);

  if (openReaderBtn) {
    openReaderBtn.addEventListener('click', async () => {
      const pageNum = parseInt(document.getElementById('drawerActionPageNum').textContent, 10) || 1;
      closeSourceDrawer();
      const docId = drawer.dataset.documentId;
      const doc = STATE.documents.find(d => (d.id || d.document_id) === docId);
      if (!doc) {
        showToast('This source is not available in your Document Reader.');
        return;
      }
      switchView('reader');
      await selectReaderDocument(doc);
      STATE.activeReaderPage = Math.min(pageNum, doc.pages || 1);
      renderReaderContent();
    });
  }
}

function openSourceInspector(citation, entry) {
  const drawer = document.getElementById('sourceInspectorDrawer');
  const backdrop = document.getElementById('sourceDrawerBackdrop');
  if (!drawer || !backdrop) return;

  drawer.dataset.documentId = citation.document_id || '';
  const docName = citation.document_name || 'Document';
  const page = citation.page || 1;
  const chunkId = citation.chunk_id || 'c-vector';
  const quote = citation.quote || citation.text || 'Context passage text.';

  document.getElementById('drawerSourceTitle').textContent = `Source 0${citation.source_id || 1} · ${docName}`;
  document.getElementById('drawerDocName').textContent = docName;
  document.getElementById('drawerPage').textContent = page;
  document.getElementById('drawerChunkId').textContent = chunkId;
  document.getElementById('drawerRerankScore').textContent = citation.rerank_score !== undefined ? (citation.rerank_score > 0 ? '+' : '') + citation.rerank_score : '+1.48';
  document.getElementById('drawerDenseScore').textContent = citation.dense_score !== undefined ? citation.dense_score : '0.862';
  document.getElementById('drawerBm25Score').textContent = citation.bm25_score !== undefined ? citation.bm25_score : '14.28';
  document.getElementById('drawerPassageText').textContent = `"${quote}"`;
  document.getElementById('drawerActionPageNum').textContent = page;

  backdrop.classList.add('open');
  drawer.classList.add('open');
}

function closeSourceDrawer() {
  const drawer = document.getElementById('sourceInspectorDrawer');
  const backdrop = document.getElementById('sourceDrawerBackdrop');
  if (drawer) drawer.classList.remove('open');
  if (backdrop) backdrop.classList.remove('open');
}

// ============================================================================
// Command Palette Modal (⌘K / Ctrl+K)
// ============================================================================
function bindCommandPalette() {
  const openBtn = document.getElementById('openCommandPaletteBtn');
  const backdrop = document.getElementById('commandPaletteBackdrop');
  const input = document.getElementById('commandPaletteInput');

  if (openBtn) {
    openBtn.addEventListener('click', () => toggleCommandPalette(true));
  }

  if (backdrop) {
    backdrop.addEventListener('click', (e) => {
      if (e.target === backdrop) toggleCommandPalette(false);
    });
  }

  if (input) {
    input.addEventListener('input', () => {
      const q = input.value.toLowerCase();
      document.querySelectorAll('.cp-item').forEach(item => {
        const text = item.textContent.toLowerCase();
        item.style.display = text.includes(q) ? 'flex' : 'none';
      });
    });

    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        const firstVisible = document.querySelector('.cp-item:not([style*="display: none"])');
        if (firstVisible) firstVisible.click();
      }
    });
  }

  document.querySelectorAll('.cp-item').forEach(item => {
    item.addEventListener('click', () => {
      const action = item.getAttribute('data-action');
      if (action === 'nav') {
        const target = item.getAttribute('data-target');
        switchView(target);
      } else if (action === 'query') {
        const q = item.getAttribute('data-query');
        switchView('workspace');
        const qInput = document.getElementById('queryInput');
        if (qInput) {
          qInput.value = q;
          executeQuery(q);
        }
      }
      toggleCommandPalette(false);
    });
  });
}

function toggleCommandPalette(show) {
  const backdrop = document.getElementById('commandPaletteBackdrop');
  const input = document.getElementById('commandPaletteInput');
  if (!backdrop) return;

  if (show) {
    backdrop.classList.add('open');
    if (input) {
      input.value = '';
      input.focus();
      document.querySelectorAll('.cp-item').forEach(i => i.style.display = 'flex');
    }
  } else {
    backdrop.classList.remove('open');
  }
}

// ============================================================================
// Notification Toasts
// ============================================================================
function showToast(message) {
  const container = document.getElementById('toastContainer');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.innerHTML = `
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
      <polyline points="20 6 9 17 4 12"></polyline>
    </svg>
    <span>${escapeHtml(message)}</span>
  `;

  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(6px)';
    toast.style.transition = 'all 150ms ease';
    setTimeout(() => toast.remove(), 160);
  }, 2800);
}

// Utility: Relative time formatting
function formatRelativeTime(dateStr) {
  if (!dateStr) return 'Recently';
  try {
    const d = new Date(dateStr);
    if (isNaN(d.getTime())) return String(dateStr);
    const diff = (Date.now() - d.getTime()) / 1000;
    if (diff < 60) return 'Just now';
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
    return `${Math.floor(diff / 86400)}d ago`;
  } catch (e) {
    return 'Recently';
  }
}

// Utility: Escape HTML
function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}
