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
  const sidebarEmptyEl = document.getElementById('chat-sidebar-empty');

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
      const payload = {
        message: message,
        conversation_id: convInput && convInput.value ? Number(convInput.value) : null,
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
});
