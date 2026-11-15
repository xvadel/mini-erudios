// backend/src/erudios/web/static/chat.js
/* Simple client‑side renderer for the agent JSONL trace.
   The server renders the trace JSON (escaped) into a <pre> with id="timeline-data".
   This script parses the JSONL, builds a <ul> list, and inserts it into #timeline-list.
   It also provides a basic "copy to clipboard" for each entry.
*/

document.addEventListener('DOMContentLoaded', function () {
  const pre = document.getElementById('timeline-data');
  const ul = document.getElementById('timeline-list');
  if (!pre || !ul) return;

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
      copyBtn.style.marginLeft = '8px';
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
});

