// backend/src/erudios/web/static/chat.js
/* Client-side handlers for:
   1. Personalized Conversational RAG Chat (/api/chat + rich safe message formatting).
   2. Chat History live sync and recall.
   3. Optional Web Discovery Agent JSONL audit trace timeline.
*/

document.addEventListener('DOMContentLoaded', function () {
  // 1. Agent timeline rendering (only present in optional ?q=... agent mode)
  const pre = document.getElementById('timeline-data');
  const ul = document.getElementById('timeline-list');
  if (pre && ul) {
    const lines = pre.textContent.trim().split('\n').filter(Boolean);
    lines.forEach(line => {
      try {
        const entry = JSON.parse(line);
        const li = document.createElement('li');
        const title = document.createElement('strong');
        title.textContent = `[${entry.step_index}] ${entry.type}`;
        const body = document.createElement('pre');
        body.textContent = JSON.stringify(entry.content, null, 2);
        const copyBtn = document.createElement('button');
        copyBtn.textContent = 'Copy';
        copyBtn.className = 'btn btn-secondary btn-sm';
        copyBtn.addEventListener('click', () => {
          navigator.clipboard.writeText(JSON.stringify(entry, null, 2));
          copyBtn.textContent = 'Copied';
          setTimeout(() => (copyBtn.textContent = 'Copy'), 1500);
        });
        li.appendChild(title);
        li.appendChild(document.createTextNode(' – ' + entry.thinking));
        li.appendChild(body);
        li.appendChild(copyBtn);
        ul.appendChild(li);
      } catch (e) {
        // malformed line – ignore
      }
    });
  }

  // 2. Safe DOM-based Markdown-to-rich-UI renderer (no innerHTML on untrusted text)
  function appendInlineFormatted(container, text) {
    const tokenRe = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\((?:https?:\/\/|\/)[^)\s]+\))/g;
    let lastIndex = 0;
    let match;

    while ((match = tokenRe.exec(text)) !== null) {
      if (match.index > lastIndex) {
        container.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith('**') && token.endsWith('**')) {
        const strong = document.createElement('strong');
        strong.className = 'chat-md-strong';
        strong.textContent = token.slice(2, -2);
        container.appendChild(strong);
      } else if (token.startsWith('*') && token.endsWith('*')) {
        const em = document.createElement('em');
        em.className = 'chat-md-em';
        em.textContent = token.slice(1, -1);
        container.appendChild(em);
      } else if (token.startsWith('`') && token.endsWith('`')) {
        const code = document.createElement('code');
        code.className = 'chat-md-inline-code';
        code.textContent = token.slice(1, -1);
        container.appendChild(code);
      } else if (token.startsWith('[')) {
        const linkMatch = token.match(/^\[([^\]]+)\]\(((?:https?:\/\/|\/)[^)\s]+)\)$/);
        if (linkMatch) {
          const a = document.createElement('a');
          a.className = 'chat-md-link';
          a.href = linkMatch[2];
          a.textContent = linkMatch[1];
          if (linkMatch[2].startsWith('http')) {
            a.target = '_blank';
            a.rel = 'noopener noreferrer';
          }
          container.appendChild(a);
        } else {
          container.appendChild(document.createTextNode(token));
        }
      }
      lastIndex = tokenRe.lastIndex;
    }

    if (lastIndex < text.length) {
      container.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function renderFormattedMessage(targetEl, rawText) {
    targetEl.textContent = '';
    const text = String(rawText || '').replace(/\r\n/g, '\n');
    const lines = text.split('\n');
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      // Fenced code blocks
      if (line.trim().startsWith('```')) {
        const codeLines = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith('```')) {
          codeLines.push(lines[i]);
          i += 1;
        }
        i += 1;
        const preEl = document.createElement('pre');
        preEl.className = 'chat-md-pre';
        const codeEl = document.createElement('code');
        codeEl.className = 'chat-md-codeblock';
        codeEl.textContent = codeLines.join('\n');
        preEl.appendChild(codeEl);
        targetEl.appendChild(preEl);
        continue;
      }

      if (!line.trim()) {
        i += 1;
        continue;
      }

      // Headings (#, ##, ###, ####)
      const headingMatch = line.match(/^\s{0,3}#{1,4}\s+(.+)$/);
      if (headingMatch) {
        const h = document.createElement('h4');
        h.className = 'chat-md-h';
        appendInlineFormatted(h, headingMatch[1].trim());
        targetEl.appendChild(h);
        i += 1;
        continue;
      }

      // Blockquote (> ...)
      if (/^\s*>\s?/.test(line)) {
        const quoteLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          quoteLines.push(lines[i].replace(/^\s*>\s?/, ''));
          i += 1;
        }
        const bq = document.createElement('blockquote');
        bq.className = 'chat-md-quote';
        appendInlineFormatted(bq, quoteLines.join(' '));
        targetEl.appendChild(bq);
        continue;
      }

      // Unordered list (- or *)
      if (/^\s*[-*]\s+/.test(line)) {
        const ulEl = document.createElement('ul');
        ulEl.className = 'chat-md-list';
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          const liEl = document.createElement('li');
          appendInlineFormatted(liEl, lines[i].replace(/^\s*[-*]\s+/, ''));
          ulEl.appendChild(liEl);
          i += 1;
        }
        targetEl.appendChild(ulEl);
        continue;
      }

      // Ordered list (1. ...)
      if (/^\s*\d+[.)]\s+/.test(line)) {
        const olEl = document.createElement('ol');
        olEl.className = 'chat-md-list';
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
          const liEl = document.createElement('li');
          appendInlineFormatted(liEl, lines[i].replace(/^\s*\d+[.)]\s+/, ''));
          olEl.appendChild(liEl);
          i += 1;
        }
        targetEl.appendChild(olEl);
        continue;
      }

      // Standard paragraph
      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].trim().startsWith('```') &&
        !/^\s{0,3}#{1,4}\s+/.test(lines[i]) &&
        !/^\s*>\s?/.test(lines[i]) &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+[.)]\s+/.test(lines[i])
      ) {
        paraLines.push(lines[i].trim());
        i += 1;
      }
      const pEl = document.createElement('p');
      pEl.className = 'chat-md-p';
      appendInlineFormatted(pEl, paraLines.join(' '));
      targetEl.appendChild(pEl);
    }
  }

  // Upgrade server-rendered assistant messages on initial load / recall
  document.querySelectorAll('.chat-msg-body[data-raw-markdown="true"]').forEach(el => {
    renderFormattedMessage(el, el.textContent);
    el.removeAttribute('data-raw-markdown');
  });

  // 3. Conversational RAG Chat form
  const form = document.getElementById('chat-rag-form');
  const input = document.getElementById('chat-message-input');
  const convInput = document.getElementById('chat-conversation-id');
  const messagesBox = document.getElementById('chat-messages');
  const loadingEl = document.getElementById('chat-loading');
  const errorEl = document.getElementById('chat-error-banner');
  const submitBtn = document.getElementById('chat-submit-btn');
  const convListEl = document.getElementById('chat-conv-list');
  const convSearchEl = document.getElementById('chat-conv-search');
  const sidebarEmptyEl = document.getElementById('chat-sidebar-empty');

  if (convSearchEl && convListEl) {
    convSearchEl.addEventListener('input', () => {
      const q = convSearchEl.value.trim().toLowerCase();
      convListEl.querySelectorAll('li').forEach(li => {
        const title = (li.textContent || '').toLowerCase();
        li.style.display = (!q || title.includes(q)) ? '' : 'none';
      });
    });
  }

  function _readCsrfCookieOrInput() {
    const inp = document.getElementById('chat-csrf-token');
    if (inp && inp.value) return inp.value;
    const match = document.cookie.match(/(?:^|;\s*)csrf_token=([^;]+)/);
    return match ? decodeURIComponent(match[1]) : '';
  }

  if (convListEl) {
    convListEl.addEventListener('click', async function (e) {
      const renameBtn = e.target.closest('.chat-conv-rename-btn');
      if (renameBtn) {
        e.preventDefault();
        const cid = renameBtn.getAttribute('data-conv-id');
        const li = renameBtn.closest('li');
        const titleEl = li ? li.querySelector('.chat-conv-title') : null;
        const currentTitle = titleEl ? titleEl.textContent.trim() : '';
        const nextTitle = window.prompt('Rename conversation:', currentTitle);
        if (!nextTitle || !nextTitle.trim()) return;
        const resp = await fetch('/api/chat/conversations/' + encodeURIComponent(cid), {
          method: 'PATCH',
          headers: {
            'Content-Type': 'application/json',
            'X-CSRF-Token': _readCsrfCookieOrInput(),
          },
          body: JSON.stringify({ title: nextTitle.trim() }),
        });
        if (resp.ok) {
          const data = await resp.json();
          if (titleEl) titleEl.textContent = data.title || nextTitle.trim();
        } else if (errorEl) {
          errorEl.textContent = 'Could not rename conversation.';
          errorEl.style.display = 'block';
        }
        return;
      }

      const delBtn = e.target.closest('.chat-conv-delete-btn');
      if (delBtn) {
        e.preventDefault();
        const cid = delBtn.getAttribute('data-conv-id');
        if (!window.confirm('Delete this conversation and all its messages permanently?')) return;
        const resp = await fetch('/api/chat/conversations/' + encodeURIComponent(cid), {
          method: 'DELETE',
          headers: { 'X-CSRF-Token': _readCsrfCookieOrInput() },
        });
        if (resp.ok) {
          if (convInput && String(convInput.value) === String(cid)) {
            window.location.href = '/chat';
            return;
          }
          const li = delBtn.closest('li');
          if (li) li.remove();
          if (convListEl.children.length === 0 && sidebarEmptyEl) {
            sidebarEmptyEl.style.display = 'block';
          }
        } else if (errorEl) {
          errorEl.textContent = 'Could not delete conversation.';
          errorEl.style.display = 'block';
        }
      }
    });
  }

  const clearAllBtn = document.getElementById('chat-clear-all-btn');
  if (clearAllBtn) {
    clearAllBtn.addEventListener('click', async function () {
      if (!window.confirm('Clear all saved conversations and messages permanently?')) return;
      const resp = await fetch('/api/chat/conversations/clear', {
        method: 'POST',
        headers: { 'X-CSRF-Token': _readCsrfCookieOrInput() },
      });
      if (resp.ok) {
        window.location.href = '/chat';
      } else if (errorEl) {
        errorEl.textContent = 'Could not clear conversations.';
        errorEl.style.display = 'block';
      }
    });
  }

  if (!form || !input || !messagesBox) return;

  function upsertHistoryEntry(convId, title) {
    if (!convListEl || !convId) return;
    if (sidebarEmptyEl) sidebarEmptyEl.style.display = 'none';

    convListEl.querySelectorAll('.chat-conv-link').forEach(a => a.classList.remove('active'));
    let link = convListEl.querySelector(`.chat-conv-link[data-conv-id="${convId}"]`);
    const today = new Date().toISOString().slice(0, 10);

    if (!link) {
      const li = document.createElement('li');
      link = document.createElement('a');
      link.href = '/chat?conversation_id=' + encodeURIComponent(convId);
      link.dataset.convId = String(convId);
      link.className = 'chat-conv-link active';

      const titleSpan = document.createElement('span');
      titleSpan.className = 'chat-conv-title';
      titleSpan.textContent = title || 'Conversation';

      const metaSpan = document.createElement('span');
      metaSpan.className = 'chat-conv-meta';
      metaSpan.textContent = '2 msgs · ' + today;

      link.appendChild(titleSpan);
      link.appendChild(metaSpan);
      li.appendChild(link);
      convListEl.prepend(li);
    } else {
      link.classList.add('active');
      const titleSpan = link.querySelector('.chat-conv-title');
      if (titleSpan && title && titleSpan.textContent === 'New Conversation') {
        titleSpan.textContent = title;
      }
      const metaSpan = link.querySelector('.chat-conv-meta');
      if (metaSpan) {
        const match = metaSpan.textContent.match(/^(\d+)/);
        const nextCount = (match ? Number(match[1]) : 0) + 2;
        metaSpan.textContent = `${nextCount} msgs · ${today}`;
      }
      if (link.parentElement) {
        convListEl.prepend(link.parentElement);
      }
    }
  }

  function appendUserBubble(text) {
    const emptyState = document.getElementById('chat-empty-state');
    if (emptyState) emptyState.remove();

    const div = document.createElement('div');
    div.className = 'chat-bubble-user';
    div.textContent = text;
    messagesBox.appendChild(div);
  }

  function makeBadge(usage) {
    const span = document.createElement('span');
    if (usage === 'library') {
      span.className = 'chip chat-usage-badge usage-library';
      span.textContent = 'From Your Library';
    } else if (usage === 'combined') {
      span.className = 'chip chat-usage-badge usage-combined';
      span.textContent = 'Combined (Library + General)';
    } else {
      span.className = 'chip chat-usage-badge usage-general';
      span.textContent = 'General Knowledge';
    }
    return span;
  }

  function appendAssistantBubble(data) {
    const card = document.createElement('div');
    card.className = 'chat-bubble-assistant';

    const header = document.createElement('div');
    header.className = 'chat-msg-header';
    const label = document.createElement('span');
    label.className = 'chat-msg-author';
    label.textContent = 'Assistant';
    header.appendChild(label);
    header.appendChild(makeBadge(data.knowledge_usage || 'general'));
    card.appendChild(header);

    const body = document.createElement('div');
    body.className = 'chat-msg-body';
    renderFormattedMessage(body, data.answer || '');
    card.appendChild(body);

    const sources = Array.isArray(data.sources) ? data.sources : [];
    if (sources.length > 0) {
      const srcWrap = document.createElement('div');
      srcWrap.className = 'chat-sources';
      const srcTitle = document.createElement('div');
      srcTitle.className = 'chat-sources-title';
      srcTitle.textContent = 'Library Sources Used';
      srcWrap.appendChild(srcTitle);

      const list = document.createElement('ul');
      list.className = 'chat-sources-list';
      sources.forEach(src => {
        const li = document.createElement('li');
        li.className = 'chat-source-item';

        const docLink = document.createElement('a');
        docLink.href = '/doc/' + encodeURIComponent(src.document_id);
        docLink.className = 'chat-source-doc';
        docLink.textContent = src.title || src.document_id;
        li.appendChild(docLink);

        if (src.url) {
          const extLink = document.createElement('a');
          extLink.href = src.url;
          extLink.target = '_blank';
          extLink.rel = 'noopener';
          extLink.className = 'chat-source-ext';
          extLink.textContent = '(original)';
          li.appendChild(extLink);
        }

        if (src.source_kind === 'uploaded_paper') {
          const kindSpan = document.createElement('span');
          kindSpan.className = 'chip chat-source-kind kind-uploaded';
          kindSpan.textContent = 'Uploaded Paper';
          li.appendChild(kindSpan);
        } else if (src.source_kind === 'academic_paper') {
          const kindSpan = document.createElement('span');
          kindSpan.className = 'chip chat-source-kind kind-academic';
          kindSpan.textContent = 'Academic Paper';
          li.appendChild(kindSpan);
        } else if (src.source_kind === 'discovered_source') {
          const kindSpan = document.createElement('span');
          kindSpan.className = 'chip chat-source-kind kind-discovered';
          kindSpan.textContent = 'Discovered Source';
          li.appendChild(kindSpan);
        }

        const relSpan = document.createElement('span');
        relSpan.className = 'chat-source-rel';
        relSpan.textContent = 'relevance: ' + Number(src.relevance || 0).toFixed(2);
        li.appendChild(relSpan);

        list.appendChild(li);
      });
      srcWrap.appendChild(list);
      card.appendChild(srcWrap);
    }

    messagesBox.appendChild(card);
  }

  input.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      form.requestSubmit();
    }
  });

  form.addEventListener('submit', async function (e) {
    e.preventDefault();
    const message = input.value.trim();
    if (!message) return;

    if (errorEl) {
      errorEl.style.display = 'none';
      errorEl.textContent = '';
    }
    appendUserBubble(message);
    input.value = '';
    if (loadingEl) loadingEl.style.display = 'block';
    if (submitBtn) submitBtn.disabled = true;

    try {
      const activeResearch = getActiveResearchContext();
      const payload = {
        message: message,
        conversation_id: convInput && convInput.value ? Number(convInput.value) : null,
        research_doc_id: activeResearch ? activeResearch.doc_id : null,
        research_session_id: activeSessionId,
        focus_topic: activeResearch ? activeResearch.topic : (activeSessionTopic || null),
      };
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      const wasNew = !(convInput && convInput.value);
      if (convInput && data.conversation_id) {
        convInput.value = String(data.conversation_id);
      }
      if (!resp.ok || !data.ok) {
        if (errorEl) {
          errorEl.textContent = data.error || 'Failed to generate response.';
          errorEl.style.display = 'block';
        }
      }
      if (data.answer) {
        appendAssistantBubble(data);
      }
      if (data.conversation_id) {
        upsertHistoryEntry(data.conversation_id, data.conversation_title);
      }
      if (wasNew && data.conversation_id) {
        window.history.replaceState({}, '', '/chat?conversation_id=' + encodeURIComponent(data.conversation_id));
      }
    } catch (err) {
      if (errorEl) {
        errorEl.textContent = 'Network error sending message. Please try again.';
        errorEl.style.display = 'block';
      }
    } finally {
      if (loadingEl) loadingEl.style.display = 'none';
      if (submitBtn) submitBtn.disabled = false;
      input.focus();
    }
  });

  // 4. Research Document Upload, LLM Topic Analysis & Topic Card Selection (M2)
  const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
  const ALLOWED_EXTS = new Set(['.pdf', '.docx', '.md']);
  const attachBtn = document.getElementById('research-attach-btn');
  const fileInput = document.getElementById('research-file-input');
  const previewEl = document.getElementById('research-attachment-preview');
  const previewExtEl = document.getElementById('research-attachment-ext');
  const previewNameEl = document.getElementById('research-attachment-name');
  const previewSizeEl = document.getElementById('research-attachment-size');
  const removeBtn = document.getElementById('research-attachment-remove');
  const uploadBtn = document.getElementById('research-upload-btn');
  const statusEl = document.getElementById('research-upload-status');
  const docsPanel = document.getElementById('research-docs-panel');
  const csrfInput = document.getElementById('chat-csrf-token');
  const uploadsDataEl = document.getElementById('research-uploads-data');

  let pendingFile = null;
  let isBusy = false;
  let activeResearchDocId = null;
  let activeSessionId = null;
  let activeSessionTopic = null;
  const uploadStore = new Map();

  function getActiveResearchContext() {
    if (activeResearchDocId && uploadStore.has(activeResearchDocId)) {
      const rec = uploadStore.get(activeResearchDocId);
      const sel = Array.isArray(rec.selected_topics) ? rec.selected_topics : [];
      return { doc_id: rec.doc_id, topic: sel.length > 0 ? sel[0] : null };
    }
    for (const rec of uploadStore.values()) {
      const sel = Array.isArray(rec.selected_topics) ? rec.selected_topics : [];
      if (sel.length > 0) {
        return { doc_id: rec.doc_id, topic: sel[0] };
      }
    }
    return null;
  }

  function getCsrfToken() {
    if (csrfInput && csrfInput.value) return csrfInput.value;
    const match = document.cookie.match(/(?:^|;\s*)csrf_token=([^;]+)/);
    return match ? decodeURIComponent(match[1]) : '';
  }

  function getFileExt(name) {
    const idx = String(name || '').lastIndexOf('.');
    return idx >= 0 ? name.slice(idx).toLowerCase() : '';
  }

  function formatBytes(bytes) {
    const n = Number(bytes || 0);
    if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(2) + ' MiB';
    if (n >= 1024) return Math.max(1, Math.round(n / 1024)) + ' KiB';
    return n + ' B';
  }

  function setStatus(message, kind) {
    if (!statusEl) return;
    if (!message) {
      statusEl.textContent = '';
      statusEl.className = 'research-upload-status';
      statusEl.style.display = 'none';
      return;
    }
    statusEl.textContent = message;
    statusEl.className = 'research-upload-status status-' + (kind || 'info');
    statusEl.style.display = 'block';
  }

  function setBusy(busy) {
    isBusy = busy;
    if (attachBtn) attachBtn.disabled = busy;
    if (uploadBtn) uploadBtn.disabled = busy;
    if (removeBtn) removeBtn.disabled = busy;
    if (fileInput) fileInput.disabled = busy;
  }

  function clearPendingAttachment() {
    pendingFile = null;
    if (fileInput) fileInput.value = '';
    if (previewEl) previewEl.hidden = true;
  }

  function makeLifecycleBadge(status) {
    const badge = document.createElement('span');
    const st = String(status || 'extracted').toLowerCase();
    badge.className = 'chip research-status-badge status-' + st;
    const labels = {
      uploaded: 'Uploaded',
      extracted: 'Extracted',
      analyzing: 'Analyzing...',
      analyzed: 'Analyzed',
      failed: 'Analysis Failed',
    };
    badge.textContent = labels[st] || st;
    return badge;
  }

  async function saveSelectedTopics(docId, topics, cardEl) {
    try {
      const resp = await fetch('/api/research/' + encodeURIComponent(docId) + '/topics', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRF-Token': getCsrfToken(),
        },
        body: JSON.stringify({ topics }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        setStatus(data.error || 'Could not save selected topics.', 'error');
        return;
      }
      const record = uploadStore.get(docId);
      if (record) {
        record.selected_topics = data.selected_topics || [];
        uploadStore.set(docId, record);
      }
      const selSummary = cardEl.querySelector('.research-selected-summary');
      if (selSummary) {
        selSummary.textContent = topics.length
          ? 'Selected topics: ' + topics.join(', ')
          : 'Select one or more topics to focus your discussion.';
      }
    } catch (_err) {
      setStatus('Network error while saving topic selection.', 'error');
    }
  }

  async function runAnalysis(docId, force) {
    const existing = uploadStore.get(docId);
    if (existing) {
      existing.status = 'analyzing';
      existing.analysis_error = null;
      uploadStore.set(docId, existing);
      renderDocsPanel();
    }
    setStatus('Analyzing document topics with LLM...', 'loading');

    try {
      const resp = await fetch('/api/research/' + encodeURIComponent(docId) + '/analyze', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRF-Token': getCsrfToken(),
        },
        body: JSON.stringify({ force: Boolean(force) }),
      });
      const data = await resp.json();
      const record = uploadStore.get(docId) || { doc_id: docId };

      if (!resp.ok || !data.ok) {
        record.status = 'failed';
        record.analysis_error = data.error || 'Topic analysis failed.';
        uploadStore.set(docId, record);
        setStatus('Upload saved, but analysis failed: ' + record.analysis_error, 'error');
        renderDocsPanel();
        return;
      }

      record.status = data.status || 'analyzed';
      record.analysis = data.analysis || null;
      record.analysis_model = data.model || '';
      record.analysis_error = null;
      if (Array.isArray(data.selected_topics)) {
        record.selected_topics = data.selected_topics;
      }
      uploadStore.set(docId, record);
      setStatus(
        data.cached ? 'Loaded saved topic analysis.' : 'Topic analysis complete. Select topics below.',
        'success'
      );
      renderDocsPanel();
    } catch (_err) {
      const record = uploadStore.get(docId);
      if (record) {
        record.status = 'failed';
        record.analysis_error = 'Network error during analysis. You can retry without re-uploading.';
        uploadStore.set(docId, record);
        renderDocsPanel();
      }
      setStatus('Network error during analysis. Click Retry Analysis to try again.', 'error');
    }
  }

  function renderTopicCards(record, cardEl) {
    const analysis = record.analysis;
    if (!analysis || !Array.isArray(analysis.topics) || analysis.topics.length === 0) {
      return;
    }

    const summaryEl = document.createElement('p');
    summaryEl.className = 'research-doc-summary';
    summaryEl.textContent = analysis.summary || '';
    cardEl.appendChild(summaryEl);

    const selSet = new Set(Array.isArray(record.selected_topics) ? record.selected_topics : []);
    const selSummary = document.createElement('div');
    selSummary.className = 'research-selected-summary';
    selSummary.textContent = selSet.size
      ? 'Selected topics: ' + Array.from(selSet).join(', ')
      : 'Select one or more topics to focus your discussion.';
    cardEl.appendChild(selSummary);

    const grid = document.createElement('div');
    grid.className = 'research-topics-grid';

    analysis.topics.forEach(topic => {
      const topicName = String(topic.topic_name || '').trim();
      if (!topicName) return;

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'research-topic-card' + (selSet.has(topicName) ? ' selected' : '');
      btn.setAttribute('aria-pressed', selSet.has(topicName) ? 'true' : 'false');
      btn.dataset.topicName = topicName;

      const topRow = document.createElement('div');
      topRow.className = 'research-topic-card-head';
      const titleSpan = document.createElement('span');
      titleSpan.className = 'research-topic-name';
      titleSpan.textContent = topicName;
      topRow.appendChild(titleSpan);

      const diffBadge = document.createElement('span');
      diffBadge.className = 'chip research-difficulty-badge diff-' + String(topic.difficulty || 'intermediate').toLowerCase();
      diffBadge.textContent = topic.difficulty || 'intermediate';
      topRow.appendChild(diffBadge);
      btn.appendChild(topRow);

      if (topic.explanation) {
        const expEl = document.createElement('p');
        expEl.className = 'research-topic-explanation';
        expEl.textContent = topic.explanation;
        btn.appendChild(expEl);
      }

      if (topic.relevance_in_document) {
        const relEl = document.createElement('p');
        relEl.className = 'research-topic-relevance';
        const relLabel = document.createElement('strong');
        relLabel.textContent = 'Why it matters: ';
        relEl.appendChild(relLabel);
        relEl.appendChild(document.createTextNode(topic.relevance_in_document));
        btn.appendChild(relEl);
      }

      const prereqs = Array.isArray(topic.prerequisites) ? topic.prerequisites.filter(Boolean) : [];
      if (prereqs.length > 0) {
        const preEl = document.createElement('div');
        preEl.className = 'research-topic-prereqs';
        preEl.textContent = 'Prerequisites: ' + prereqs.join(', ');
        btn.appendChild(preEl);
      }

      const metaRow = document.createElement('div');
      metaRow.className = 'research-topic-meta';
      if (topic.taxonomy_slug) {
        const taxSpan = document.createElement('span');
        taxSpan.className = 'chip research-tax-chip';
        taxSpan.textContent = topic.taxonomy_slug;
        metaRow.appendChild(taxSpan);
      }
      const evList = Array.isArray(topic.verified_evidence) ? topic.verified_evidence : [];
      if (evList.length > 0) {
        const vCount = evList.filter(e => e && e.verified).length;
        const evSpan = document.createElement('span');
        evSpan.className = 'research-evidence-badge' + (vCount === evList.length ? ' verified' : ' partial');
        evSpan.textContent = `Evidence: ${vCount}/${evList.length} verified`;
        metaRow.appendChild(evSpan);
      }
      btn.appendChild(metaRow);

      btn.addEventListener('click', () => {
        if (selSet.has(topicName)) {
          selSet.delete(topicName);
          btn.classList.remove('selected');
          btn.setAttribute('aria-pressed', 'false');
        } else {
          selSet.add(topicName);
          btn.classList.add('selected');
          btn.setAttribute('aria-pressed', 'true');
        }
        saveSelectedTopics(record.doc_id, Array.from(selSet), cardEl);
      });

      grid.appendChild(btn);
    });

    cardEl.appendChild(grid);

    // M3 Research Discovery Controls
    const discBar = document.createElement('div');
    discBar.className = 'research-discovery-bar';

    const instrInput = document.createElement('input');
    instrInput.type = 'text';
    instrInput.className = 'research-discovery-input';
    instrInput.placeholder = 'Optional focus (e.g. recent developments, practical applications, academic papers)';
    instrInput.value = record.discovery_instructions || '';
    discBar.appendChild(instrInput);

    const discBtn = document.createElement('button');
    discBtn.type = 'button';
    discBtn.className = 'btn btn-primary btn-sm research-discover-btn';
    discBtn.textContent = 'Discover Research';
    discBtn.disabled = isBusy || selSet.size === 0;
    discBtn.addEventListener('click', () => {
      const activeTopics = Array.from(selSet);
      if (activeTopics.length === 0) {
        setStatus('Select at least one topic before running Discover Research.', 'error');
        return;
      }
      activeResearchDocId = record.doc_id;
      runDiscovery(record.doc_id, activeTopics[0], instrInput.value.trim());
    });
    discBar.appendChild(discBtn);
    cardEl.appendChild(discBar);

    renderDiscoverySection(record, cardEl);
  }

  async function runDiscovery(docId, topic, instructions) {
    if (isBusy) return;
    setBusy(true);
    setStatus('Generating search queries and discovering external sources for "' + topic + '"...', 'loading');
    try {
      const resp = await fetch('/api/research/' + encodeURIComponent(docId) + '/discover', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRF-Token': getCsrfToken(),
        },
        body: JSON.stringify({ topic, instructions }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        setStatus(data.error || 'Research discovery failed.', 'error');
        return;
      }
      const record = uploadStore.get(docId);
      if (record) {
        record.discovery_objective = data.objective || '';
        record.discovery_queries = Array.isArray(data.queries) ? data.queries : [];
        record.discovery_sources = Array.isArray(data.sources) ? data.sources : [];
        record.discovery_instructions = instructions || '';
        uploadStore.set(docId, record);
      }
      const count = Array.isArray(data.sources) ? data.sources.length : 0;
      setStatus(
        count > 0
          ? `Discovered ${count} source(s). Review and click Save to Library for sources you want to cite.`
          : 'No suitable external sources were found for this topic.',
        count > 0 ? 'success' : 'info'
      );
      renderDocsPanel();
    } catch (_err) {
      setStatus('Network error during research discovery. Please try again.', 'error');
    } finally {
      setBusy(false);
    }
  }

  async function saveDiscoveredSource(docId, sourceId, btnEl) {
    if (btnEl) {
      btnEl.disabled = true;
      btnEl.textContent = 'Saving...';
    }
    try {
      const resp = await fetch('/api/research/sources/' + encodeURIComponent(sourceId) + '/save', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRF-Token': getCsrfToken(),
        },
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        setStatus(data.error || 'Could not save discovered source.', 'error');
        if (btnEl) {
          btnEl.disabled = false;
          btnEl.textContent = 'Save to Library';
        }
        return;
      }
      const record = uploadStore.get(docId);
      if (record && Array.isArray(record.discovery_sources)) {
        const match = record.discovery_sources.find(s => Number(s.id) === Number(sourceId));
        if (match) {
          match.save_status = 'saved';
          match.saved_doc_id = data.saved_doc_id;
          match.extraction_error = null;
        }
        uploadStore.set(docId, record);
      }
      setStatus('Source saved privately to your library and ready for Chat RAG.', 'success');
      renderDocsPanel();
    } catch (_err) {
      setStatus('Network error while saving source.', 'error');
      if (btnEl) {
        btnEl.disabled = false;
        btnEl.textContent = 'Save to Library';
      }
    }
  }

  function renderDiscoverySection(record, cardEl) {
    const queries = Array.isArray(record.discovery_queries) ? record.discovery_queries : [];
    const sources = Array.isArray(record.discovery_sources) ? record.discovery_sources : [];
    if (queries.length === 0 && sources.length === 0) return;

    const wrap = document.createElement('div');
    wrap.className = 'research-discovery-results';

    if (queries.length > 0) {
      const qHead = document.createElement('div');
      qHead.className = 'research-discovery-heading';
      qHead.textContent = record.discovery_objective
        ? 'Discovery Queries — ' + record.discovery_objective
        : 'Discovery Queries';
      wrap.appendChild(qHead);

      const qList = document.createElement('div');
      qList.className = 'research-query-pills';
      queries.forEach(q => {
        const pill = document.createElement('span');
        pill.className = 'chip research-query-chip';
        pill.textContent = `${q.query} (${q.intent})`;
        qList.appendChild(pill);
      });
      wrap.appendChild(qList);
    }

    if (sources.length === 0) {
      const emptyEl = document.createElement('p');
      emptyEl.className = 'research-doc-meta';
      emptyEl.textContent = 'No trustworthy external sources were discovered for these queries.';
      wrap.appendChild(emptyEl);
      cardEl.appendChild(wrap);
      return;
    }

    const sHead = document.createElement('div');
    sHead.className = 'research-discovery-heading';
    sHead.textContent = `Discovered Sources (${sources.length})`;
    wrap.appendChild(sHead);

    const grid = document.createElement('div');
    grid.className = 'research-sources-grid';

    sources.forEach(src => {
      const sCard = document.createElement('div');
      sCard.className = 'research-source-card' + (src.save_status === 'saved' ? ' is-saved' : '');

      const top = document.createElement('div');
      top.className = 'research-source-head';
      const titleLink = document.createElement('a');
      titleLink.href = src.url;
      titleLink.target = '_blank';
      titleLink.rel = 'noopener noreferrer';
      titleLink.className = 'research-source-title';
      titleLink.textContent = src.title || src.url;
      top.appendChild(titleLink);

      const extBadge = document.createElement('span');
      extBadge.className = 'chip research-extract-badge extract-' + String(src.extraction_status || 'found');
      extBadge.textContent =
        src.extraction_status === 'extracted'
          ? 'Extracted'
          : src.extraction_status === 'failed'
            ? 'Extraction Failed'
            : 'Found';
      top.appendChild(extBadge);
      sCard.appendChild(top);

      const meta = document.createElement('div');
      meta.className = 'research-source-meta';
      const pubText = src.published_at ? src.published_at : 'Unknown';
      const typeLabel = String(src.source_type || 'other').replace(/_/g, ' ');
      meta.textContent = `${typeLabel} · ${src.domain || 'web'} · Published: ${pubText}`;
      sCard.appendChild(meta);

      if (src.description) {
        const desc = document.createElement('p');
        desc.className = 'research-source-desc';
        desc.textContent = src.description;
        sCard.appendChild(desc);
      }

      if (src.extraction_error) {
        const err = document.createElement('div');
        err.className = 'research-source-error';
        err.textContent = src.extraction_error;
        sCard.appendChild(err);
      }

      const actions = document.createElement('div');
      actions.className = 'research-source-actions';
      if (src.save_status === 'saved' && src.saved_doc_id) {
        const savedLink = document.createElement('a');
        savedLink.href = '/doc/' + encodeURIComponent(src.saved_doc_id);
        savedLink.className = 'chip research-saved-badge';
        savedLink.textContent = 'Saved to Library';
        actions.appendChild(savedLink);
      } else if (src.extraction_status === 'extracted') {
        const saveBtn = document.createElement('button');
        saveBtn.type = 'button';
        saveBtn.className = 'btn btn-secondary btn-sm';
        saveBtn.textContent = src.save_status === 'failed' ? 'Retry Save' : 'Save to Library';
        saveBtn.addEventListener('click', () => saveDiscoveredSource(record.doc_id, src.id, saveBtn));
        actions.appendChild(saveBtn);
      }
      sCard.appendChild(actions);

      grid.appendChild(sCard);
    });

    wrap.appendChild(grid);
    cardEl.appendChild(wrap);
  }

  function renderDocsPanel() {
    if (!docsPanel) return;
    docsPanel.textContent = '';
    const records = Array.from(uploadStore.values());
    if (records.length === 0) {
      docsPanel.style.display = 'none';
      return;
    }
    docsPanel.style.display = 'flex';

    records.forEach(record => {
      const card = document.createElement('div');
      card.className = 'research-doc-card';
      card.dataset.docId = record.doc_id;

      const header = document.createElement('div');
      header.className = 'research-doc-header';

      const titleWrap = document.createElement('div');
      titleWrap.className = 'research-doc-title-wrap';
      const extChip = document.createElement('span');
      extChip.className = 'chip research-ext-badge';
      extChip.textContent = record.file_ext || '';
      titleWrap.appendChild(extChip);

      const docLink = document.createElement('a');
      docLink.href = '/doc/' + encodeURIComponent(record.doc_id);
      docLink.className = 'research-doc-title';
      docLink.textContent = record.title || record.original_name || record.doc_id;
      titleWrap.appendChild(docLink);
      header.appendChild(titleWrap);

      const rightWrap = document.createElement('div');
      rightWrap.className = 'research-doc-actions';
      rightWrap.appendChild(makeLifecycleBadge(record.status));

      if (record.status === 'failed' || record.status === 'extracted' || record.status === 'uploaded') {
        const retryBtn = document.createElement('button');
        retryBtn.type = 'button';
        retryBtn.className = 'btn btn-secondary btn-sm';
        retryBtn.textContent = record.status === 'failed' ? 'Retry Analysis' : 'Analyze Topics';
        retryBtn.disabled = isBusy;
        retryBtn.addEventListener('click', () => runAnalysis(record.doc_id, true));
        rightWrap.appendChild(retryBtn);
      } else if (record.status === 'analyzed') {
        const reBtn = document.createElement('button');
        reBtn.type = 'button';
        reBtn.className = 'btn btn-secondary btn-sm';
        reBtn.textContent = 'Re-analyze';
        reBtn.disabled = isBusy;
        reBtn.addEventListener('click', () => runAnalysis(record.doc_id, true));
        rightWrap.appendChild(reBtn);
      }

      header.appendChild(rightWrap);
      card.appendChild(header);

      const meta = document.createElement('div');
      meta.className = 'research-doc-meta';
      const parts = [];
      if (record.original_name) parts.push(record.original_name);
      if (record.file_size_bytes) parts.push(formatBytes(record.file_size_bytes));
      if (record.word_count) parts.push(record.word_count + ' words');
      if (record.page_count) parts.push(record.page_count + ' pages');
      meta.textContent = parts.join(' · ') + ' · Private to your account & searchable in Chat RAG';
      card.appendChild(meta);

      if (record.status === 'failed' && record.analysis_error) {
        const errBox = document.createElement('div');
        errBox.className = 'research-analysis-error';
        errBox.textContent = record.analysis_error;
        card.appendChild(errBox);
      }

      if (record.analysis) {
        renderTopicCards(record, card);
      }

      docsPanel.appendChild(card);
    });
  }

  // Hydrate persisted uploads rendered by server
  if (uploadsDataEl) {
    try {
      const initial = JSON.parse(uploadsDataEl.textContent || '[]');
      if (Array.isArray(initial)) {
        initial.forEach(item => {
          if (item && item.doc_id) uploadStore.set(item.doc_id, item);
        });
      }
    } catch (_err) {
      // ignore malformed bootstrap JSON
    }
    renderDocsPanel();
  }

  if (attachBtn && fileInput) {
    attachBtn.addEventListener('click', () => {
      if (!isBusy) fileInput.click();
    });

    fileInput.addEventListener('change', () => {
      const file = fileInput.files && fileInput.files[0];
      if (!file) {
        clearPendingAttachment();
        return;
      }
      const ext = getFileExt(file.name);
      if (!ALLOWED_EXTS.has(ext)) {
        clearPendingAttachment();
        setStatus('Unsupported file type. Please choose a .pdf, .docx, or .md file.', 'error');
        return;
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        clearPendingAttachment();
        setStatus('File exceeds the 5 MiB maximum upload limit.', 'error');
        return;
      }
      pendingFile = file;
      if (previewExtEl) previewExtEl.textContent = ext;
      if (previewNameEl) previewNameEl.textContent = file.name;
      if (previewSizeEl) previewSizeEl.textContent = formatBytes(file.size);
      if (previewEl) previewEl.hidden = false;
      setStatus('', 'info');
    });
  }

  if (removeBtn) {
    removeBtn.addEventListener('click', () => {
      if (!isBusy) {
        clearPendingAttachment();
        setStatus('', 'info');
      }
    });
  }

  if (uploadBtn) {
    uploadBtn.addEventListener('click', async () => {
      if (!pendingFile || isBusy) return;
      setBusy(true);
      setStatus('Uploading and extracting ' + pendingFile.name + '...', 'loading');

      try {
        const fd = new FormData();
        fd.append('file', pendingFile);
        fd.append('csrf_token', getCsrfToken());
        if (convInput && convInput.value) {
          fd.append('conversation_id', convInput.value);
        }
        const resp = await fetch('/api/research/upload', {
          method: 'POST',
          body: fd,
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          setStatus(data.error || 'Upload failed. Please check the file and try again.', 'error');
          setBusy(false);
          return;
        }

        const record = {
          doc_id: data.doc_id,
          title: data.title,
          original_name: data.original_name || pendingFile.name,
          file_ext: data.file_ext,
          file_size_bytes: data.file_size_bytes,
          page_count: data.page_count,
          word_count: data.word_count,
          status: data.status || 'extracted',
          analysis: data.analysis || null,
          analysis_error: data.analysis_error || null,
          selected_topics: Array.isArray(data.selected_topics) ? data.selected_topics : [],
        };
        uploadStore.set(record.doc_id, record);
        clearPendingAttachment();
        renderDocsPanel();
        setBusy(false);

        if (record.analysis && record.status === 'analyzed') {
          setStatus('Document already in your library with saved topic analysis.', 'success');
        } else {
          await runAnalysis(record.doc_id, false);
        }
      } catch (_err) {
        setStatus('Network error uploading file. Please try again.', 'error');
        setBusy(false);
      }
    });
  }

  // 5. M6 Dynamic Topic Discovery & Academic Search UI
  const m6QuestionEl = document.getElementById('m6-research-question');
  const m6InstrEl = document.getElementById('m6-research-instructions');
  const m6Btn = document.getElementById('m6-research-btn');
  const m6Progress = document.getElementById('m6-progress-bar');
  const m6Panel = document.getElementById('m6-sessions-panel');
  const m6DataEl = document.getElementById('research-sessions-data');

  const sessionList = [];

  const RELATIONSHIP_LABELS = {
    in_interests: 'In Your Interests',
    related_to_interests: 'Related to Your Interests',
    outside_interests: 'Outside Your Interests',
    newly_discovered: 'Newly Discovered',
  };

  const PROVIDER_LABELS = {
    semantic_scholar: 'Semantic Scholar',
    openalex: 'OpenAlex',
    crossref: 'Crossref',
    arxiv: 'arXiv',
    tavily: 'Tavily',
  };

  function matchesFilter(src, typeFilter, oaOnly, yearFilter) {
    if (oaOnly && !src.is_open_access) return false;
    if (yearFilter && String(src.year || '') !== yearFilter) return false;
    const st = String(src.source_type || 'unknown');
    if (typeFilter === 'academic') {
      return st === 'journal_article' || st === 'conference_paper' || st === 'book_chapter';
    }
    if (typeFilter === 'preprint') return st === 'preprint';
    if (typeFilter === 'web') return st === 'web_article' || st === 'technical_docs';
    if (typeFilter === 'tutorial') return st === 'tutorial';
    return true;
  }

  function renderSessionsPanel() {
    if (!m6Panel) return;
    m6Panel.textContent = '';
    if (sessionList.length === 0) {
      m6Panel.style.display = 'none';
      return;
    }
    m6Panel.style.display = 'flex';

    sessionList.forEach(sess => {
      const card = document.createElement('div');
      card.className = 'm6-session-card';

      const head = document.createElement('div');
      head.className = 'm6-session-head';
      const title = document.createElement('div');
      title.className = 'm6-session-title';
      title.textContent = (sess.main_topic || sess.research_question || 'Research Session');
      head.appendChild(title);

      if (sess.scholar_url) {
        const gsLink = document.createElement('a');
        gsLink.href = sess.scholar_url;
        gsLink.target = '_blank';
        gsLink.rel = 'noopener noreferrer';
        gsLink.className = 'btn btn-secondary btn-sm';
        gsLink.textContent = 'Google Scholar ↗';
        head.appendChild(gsLink);
      }
      card.appendChild(head);

      // Dynamic topics & interest comparison
      const topics = Array.isArray(sess.dynamic_topics) ? sess.dynamic_topics : [];
      if (topics.length > 0) {
        const tGrid = document.createElement('div');
        tGrid.className = 'm6-topics-grid';
        topics.forEach(tp => {
          const tCard = document.createElement('div');
          tCard.className = 'm6-topic-pill-card';

          const tTop = document.createElement('div');
          tTop.className = 'm6-topic-top';
          const tName = document.createElement('strong');
          tName.textContent = tp.name;
          tTop.appendChild(tName);

          const relBadge = document.createElement('span');
          const st = tp.interest_status || 'newly_discovered';
          relBadge.className = 'chip m6-rel-badge rel-' + st;
          relBadge.textContent = RELATIONSHIP_LABELS[st] || st;
          tTop.appendChild(relBadge);
          tCard.appendChild(tTop);

          if (tp.explanation) {
            const exp = document.createElement('p');
            exp.className = 'm6-topic-exp';
            exp.textContent = tp.explanation;
            tCard.appendChild(exp);
          }

          if (tp.matched_taxonomy_slug && st !== 'in_interests') {
            const addBtn = document.createElement('button');
            addBtn.type = 'button';
            addBtn.className = 'btn btn-secondary btn-sm m6-add-interest-btn';
            addBtn.textContent = `+ Add "${tp.matched_taxonomy_slug}" to My Interests`;
            addBtn.addEventListener('click', async () => {
              addBtn.disabled = true;
              const resp = await fetch('/api/research/topics/add-interest', {
                method: 'POST',
                headers: {
                  'Content-Type': 'application/json',
                  'X-CSRF-Token': _readCsrfCookieOrInput(),
                },
                body: JSON.stringify({ taxonomy_slug: tp.matched_taxonomy_slug }),
              });
              if (resp.ok) {
                tp.interest_status = 'in_interests';
                renderSessionsPanel();
                setStatus(`Added "${tp.matched_taxonomy_slug}" to My Interests.`, 'success');
              } else {
                addBtn.disabled = false;
                setStatus('Could not add topic to My Interests.', 'error');
              }
            });
            tCard.appendChild(addBtn);
          }

          tGrid.appendChild(tCard);
        });
        card.appendChild(tGrid);
      }

      // Provider status strip
      const pStatus = sess.provider_status || {};
      const pKeys = Object.keys(pStatus);
      if (pKeys.length > 0) {
        const pBar = document.createElement('div');
        pBar.className = 'm6-provider-bar';
        pKeys.forEach(pk => {
          const pill = document.createElement('span');
          const val = String(pStatus[pk] || '');
          pill.className = 'meta-pill' + (val.startsWith('error') ? ' m6-prov-err' : '');
          pill.textContent = `${PROVIDER_LABELS[pk] || pk}: ${val}`;
          pBar.appendChild(pill);
        });
        card.appendChild(pBar);
      }

      // Source filters
      const allSources = Array.isArray(sess.sources) ? sess.sources : [];
      const filterBar = document.createElement('div');
      filterBar.className = 'm6-source-filters';

      const typeSelect = document.createElement('select');
      typeSelect.className = 'm6-filter-select';
      [
        ['all', 'All Sources'],
        ['academic', 'Academic Papers'],
        ['preprint', 'Preprints (arXiv)'],
        ['web', 'Web & Docs'],
        ['tutorial', 'Tutorials'],
      ].forEach(([val, lbl]) => {
        const opt = document.createElement('option');
        opt.value = val;
        opt.textContent = lbl;
        typeSelect.appendChild(opt);
      });
      filterBar.appendChild(typeSelect);

      const years = Array.from(new Set(allSources.map(s => s.year).filter(Boolean))).sort((a, b) => b - a);
      const yearSelect = document.createElement('select');
      yearSelect.className = 'm6-filter-select';
      const anyYearOpt = document.createElement('option');
      anyYearOpt.value = '';
      anyYearOpt.textContent = 'All Years';
      yearSelect.appendChild(anyYearOpt);
      years.forEach(y => {
        const opt = document.createElement('option');
        opt.value = String(y);
        opt.textContent = String(y);
        yearSelect.appendChild(opt);
      });
      filterBar.appendChild(yearSelect);

      const oaLabel = document.createElement('label');
      oaLabel.className = 'm6-oa-toggle';
      const oaCheck = document.createElement('input');
      oaCheck.type = 'checkbox';
      oaLabel.appendChild(oaCheck);
      oaLabel.appendChild(document.createTextNode(' Open Access only'));
      filterBar.appendChild(oaLabel);

      card.appendChild(filterBar);

      const resultsGrid = document.createElement('div');
      resultsGrid.className = 'research-sources-grid';

      function paintResults() {
        resultsGrid.textContent = '';
        const filtered = allSources.filter(s =>
          matchesFilter(s, typeSelect.value, oaCheck.checked, yearSelect.value)
        );
        if (filtered.length === 0) {
          const empty = document.createElement('p');
          empty.className = 'research-doc-meta';
          empty.textContent = 'No sources match the selected filters.';
          resultsGrid.appendChild(empty);
          return;
        }
        filtered.forEach(src => {
          const sCard = document.createElement('div');
          sCard.className = 'research-source-card' + (src.save_status === 'saved' ? ' is-saved' : '');

          const top = document.createElement('div');
          top.className = 'research-source-head';
          const titleLink = document.createElement('a');
          titleLink.href = src.url;
          titleLink.target = '_blank';
          titleLink.rel = 'noopener noreferrer';
          titleLink.className = 'research-source-title';
          titleLink.textContent = src.title || src.url;
          top.appendChild(titleLink);

          const typeBadge = document.createElement('span');
          typeBadge.className = 'chip m6-type-badge';
          typeBadge.textContent = String(src.source_type || 'unknown').replace(/_/g, ' ');
          top.appendChild(typeBadge);
          sCard.appendChild(top);

          const metaParts = [];
          if (Array.isArray(src.authors) && src.authors.length > 0) {
            metaParts.push(src.authors.slice(0, 3).join(', ') + (src.authors.length > 3 ? ' et al.' : ''));
          }
          if (src.venue) metaParts.push(src.venue);
          if (src.year) metaParts.push(String(src.year));
          else metaParts.push('Year: Unknown');
          if (src.doi) metaParts.push('DOI: ' + src.doi);
          if (src.peer_review_status === 'preprint') metaParts.push('Preprint');
          else if (src.peer_review_status === 'unknown') metaParts.push('Peer review: Unknown');

          const metaEl = document.createElement('div');
          metaEl.className = 'research-source-meta';
          metaEl.textContent = metaParts.join(' · ');
          sCard.appendChild(metaEl);

          const provRow = document.createElement('div');
          provRow.className = 'm6-prov-chips';
          (Array.isArray(src.providers) ? src.providers : [src.provider]).forEach(p => {
            const pc = document.createElement('span');
            pc.className = 'chip m6-prov-chip';
            pc.textContent = PROVIDER_LABELS[p] || p;
            provRow.appendChild(pc);
          });
          if (src.is_open_access) {
            const oaChip = document.createElement('span');
            oaChip.className = 'chip m6-oa-chip';
            oaChip.textContent = 'Open Access';
            provRow.appendChild(oaChip);
          }
          sCard.appendChild(provRow);

          if (src.abstract) {
            const absEl = document.createElement('p');
            absEl.className = 'research-source-desc';
            absEl.textContent = src.abstract.length > 260 ? src.abstract.slice(0, 260) + '...' : src.abstract;
            sCard.appendChild(absEl);
          }

          const actions = document.createElement('div');
          actions.className = 'research-source-actions';
          if (src.save_status === 'saved' && src.saved_doc_id) {
            const savedLink = document.createElement('a');
            savedLink.href = '/doc/' + encodeURIComponent(src.saved_doc_id);
            savedLink.className = 'chip research-saved-badge';
            savedLink.textContent = 'Saved to Library';
            actions.appendChild(savedLink);
          } else {
            const saveBtn = document.createElement('button');
            saveBtn.type = 'button';
            saveBtn.className = 'btn btn-secondary btn-sm';
            saveBtn.textContent = 'Save to Library';
            saveBtn.addEventListener('click', async () => {
              saveBtn.disabled = true;
              saveBtn.textContent = 'Saving...';
              const resp = await fetch('/api/research/session-sources/' + encodeURIComponent(src.id) + '/save', {
                method: 'POST',
                headers: { 'X-CSRF-Token': _readCsrfCookieOrInput() },
              });
              const data = await resp.json();
              if (resp.ok && data.ok) {
                src.save_status = 'saved';
                src.saved_doc_id = data.saved_doc_id;
                activeSessionId = sess.id || sess.session_id;
                activeSessionTopic = sess.main_topic || sess.research_question;
                paintResults();
                setStatus('Saved source privately to your Library and linked to Chat RAG.', 'success');
              } else {
                saveBtn.disabled = false;
                saveBtn.textContent = 'Save to Library';
                setStatus(data.error || 'Could not save source.', 'error');
              }
            });
            actions.appendChild(saveBtn);
          }
          sCard.appendChild(actions);
          resultsGrid.appendChild(sCard);
        });
      }

      typeSelect.addEventListener('change', paintResults);
      yearSelect.addEventListener('change', paintResults);
      oaCheck.addEventListener('change', paintResults);
      paintResults();

      card.appendChild(resultsGrid);
      m6Panel.appendChild(card);
    });
  }

  if (m6DataEl) {
    try {
      const initialSessions = JSON.parse(m6DataEl.textContent || '[]');
      if (Array.isArray(initialSessions)) {
        initialSessions.forEach(s => {
          sessionList.push(s);
          if (!activeSessionId && s.id) {
            activeSessionId = s.id;
            activeSessionTopic = s.main_topic || s.research_question;
          }
        });
      }
    } catch (_err) {
      // ignore malformed bootstrap JSON
    }
    renderSessionsPanel();
  }

  if (m6Btn && m6QuestionEl) {
    m6Btn.addEventListener('click', async () => {
      const question = m6QuestionEl.value.trim();
      if (!question || isBusy) return;
      setBusy(true);
      m6Btn.disabled = true;
      if (m6Progress) m6Progress.hidden = false;
      setStatus('Running dynamic topic extraction and academic + web search...', 'loading');
      try {
        const resp = await fetch('/api/research/sessions', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-CSRF-Token': _readCsrfCookieOrInput(),
          },
          body: JSON.stringify({
            question,
            instructions: m6InstrEl ? m6InstrEl.value.trim() : '',
            origin_doc_id: activeResearchDocId,
          }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          setStatus(data.error || 'Research discovery failed.', 'error');
          return;
        }
        data.id = data.session_id;
        sessionList.unshift(data);
        activeSessionId = data.session_id;
        activeSessionTopic = data.main_topic || data.research_question;
        renderSessionsPanel();
        setStatus(`Discovered ${data.sources.length} deduplicated source(s) across academic & web providers.`, 'success');
      } catch (_err) {
        setStatus('Network error during research discovery.', 'error');
      } finally {
        if (m6Progress) m6Progress.hidden = true;
        m6Btn.disabled = false;
        setBusy(false);
      }
    });
  }
});
