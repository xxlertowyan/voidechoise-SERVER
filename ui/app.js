(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  let tab = 'register';
  let currentKey = '';
  let currentUid = '';
  let currentUser = '';
  let activeFriend = null;
  let pollTimer = null;

  function toast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.remove('hidden');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add('hidden'), 3200);
  }

  async function copy(text, msg) {
    try { await navigator.clipboard.writeText(text); }
    catch (_) {
      const r = document.createRange();
      r.selectNodeContents(document.activeElement || document.body);
    }
    toast(msg);
  }

  document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => {
    tab = b.dataset.tab;
    document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === b));
    $('submitBtn').textContent = tab === 'register' ? 'Создать бесплатный ключ' : 'Войти и получить ключ';
    $('formMsg').textContent = '';
    $('password').autocomplete = tab === 'register' ? 'new-password' : 'current-password';
  }));

  async function solvePow(prefix) {
    const ch = await (await fetch('/api/challenge')).json();
    const target = ch.prefix || prefix || '0000';
    const nonce = ch.nonce;
    for (let i = 0; i < 400000; i++) {
      const sol = i.toString(36);
      const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(nonce + sol));
      const hex = Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, '0')).join('');
      if (hex.startsWith(target)) return {pow_nonce: nonce, pow_solution: sol};
    }
    throw new Error('Не удалось пройти проверку');
  }

  $('authForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const username = $('username').value.trim();
    const password = $('password').value;
    const website = $('website') ? $('website').value : '';
    $('formMsg').textContent = 'Проверка защиты от ботов…';
    try {
      const pow = await solvePow();
      $('formMsg').textContent = 'Подождите…';
      const r = await fetch('/api/' + tab, {
        method: 'POST', headers: {'content-type': 'application/json'},
        body: JSON.stringify({username, password, website, ...pow})
      });
      const d = await r.json();
      if (!r.ok) { $('formMsg').textContent = d.detail || 'Ошибка'; return; }
      $('formMsg').textContent = '';
      currentKey = d.api_key;
      currentUid = d.uid || '';
      currentUser = d.username;
      $('keyText').textContent = d.api_key;
      $('uidText').textContent = currentUid;
      $('keyResult').classList.remove('hidden');
      $('meInfo').textContent = '';
      localStorage.setItem('vde_key', currentKey);
      await loadFriends();
      toast(tab === 'register' ? 'Ключ и ID созданы бесплатно!' : 'Добро пожаловать!');
    } catch (err) {
      $('formMsg').textContent = 'Не удалось связаться с сервером';
    }
  });

  $('copyBtn').addEventListener('click', () => copy(currentKey, 'Ключ скопирован'));
  $('copyUidBtn').addEventListener('click', () => copy(currentUid, 'ID скопирован'));

  $('meBtn').addEventListener('click', async () => {
    try {
      const r = await fetch('/api/me?key=' + encodeURIComponent(currentKey));
      const d = await r.json();
      if (!r.ok) { $('meInfo').textContent = d.detail || 'Ошибка'; return; }
      $('meInfo').textContent = `ID: ${d.uid} · Имя: ${d.username} · Запросов: ${d.calls} · Картинок: ${d.images}`;
    } catch (_) { $('meInfo').textContent = 'Сервер недоступен'; }
  });

  // ---------- ДРУЗЬЯ И ЧАТЫ ----------
  function updateMeCard() {
    $('meCard').innerHTML = currentUid
      ? `Вы: <b>${escapeHtml(currentUser)}</b><br>Ваш ID: <b>${escapeHtml(currentUid)}</b><br><span style="opacity:.75">Поделитесь ID с друзьями</span>`
      : 'Войдите или зарегистрируйтесь выше, чтобы получить персональный ID и чаты';
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }

  async function loadFriends() {
    updateMeCard();
    if (!currentKey) { $('friendList').innerHTML = '<div class="friend-empty">Нет авторизации</div>'; return; }
    try {
      const r = await fetch('/api/friends?key=' + encodeURIComponent(currentKey));
      const d = await r.json();
      const list = d.friends || [];
      const box = $('friendList');
      if (!list.length) {
        box.innerHTML = '<div class="friend-empty">Пока нет друзей. Добавьте друга по ID выше.</div>';
      } else {
        box.innerHTML = list.map((f) => `
          <div class="friend-item ${activeFriend === f.uid ? 'active' : ''}" data-uid="${escapeHtml(f.uid)}">
            <div class="friend-avatar">${escapeHtml(f.username[0].toUpperCase())}</div>
            <div class="friend-meta"><b>${escapeHtml(f.username)}</b><small>${escapeHtml(f.uid)}</small></div>
          </div>`).join('');
        box.querySelectorAll('.friend-item').forEach((el) => el.addEventListener('click', () => {
          activeFriend = el.dataset.uid;
          const f = list.find((x) => x.uid === activeFriend);
          $('chatHead').textContent = f ? `${f.username} · ${f.uid}` : activeFriend;
          $('chatInput').disabled = false;
          $('chatSendBtn').disabled = false;
          loadFriends();
          loadMessages();
          if (pollTimer) clearInterval(pollTimer);
          pollTimer = setInterval(loadMessages, 2500);
        }));
      }
    } catch (_) {}
  }

  async function loadMessages() {
    if (!currentKey || !activeFriend) return;
    try {
      const r = await fetch('/api/messages?key=' + encodeURIComponent(currentKey) +
        '&with_uid=' + encodeURIComponent(activeFriend));
      const d = await r.json();
      const box = $('chatMessages');
      box.innerHTML = (d.messages || []).map((m) =>
        `<div class="bubble-chat ${m.from === currentUid ? 'me' : 'them'}">${escapeHtml(m.text)}</div>`
      ).join('') || '<div class="friend-empty">Начните переписку — напишите первое сообщение</div>';
      box.scrollTop = box.scrollHeight;
    } catch (_) {}
  }

  $('addFriendBtn').addEventListener('click', async () => {
    if (!currentKey) { $('friendMsg').textContent = 'Сначала зарегистрируйтесь'; return; }
    const q = $('friendQuery').value.trim();
    if (!q) return;
    $('friendMsg').textContent = 'Ищем…';
    try {
      let uid = q.toUpperCase();
      if (!uid.startsWith('VD-')) {
        const sr = await fetch('/api/users/search?q=' + encodeURIComponent(q) + '&key=' + encodeURIComponent(currentKey));
        const sd = await sr.json();
        if (!sd.users || !sd.users.length) { $('friendMsg').textContent = 'Пользователь не найден'; return; }
        uid = sd.users[0].uid;
      }
      const r = await fetch('/api/friends/add', {
        method: 'POST', headers: {'content-type': 'application/json'},
        body: JSON.stringify({key: currentKey, uid})
      });
      const d = await r.json();
      if (!r.ok) { $('friendMsg').textContent = d.detail || 'Ошибка'; return; }
      $('friendMsg').textContent = `Друг добавлен: ${d.friend.username} (${d.friend.uid})`;
      $('friendQuery').value = '';
      await loadFriends();
    } catch (_) { $('friendMsg').textContent = 'Ошибка сети'; }
  });

  async function sendChat() {
    if (!currentKey || !activeFriend) return;
    const inp = $('chatInput');
    const text = inp.value.trim();
    if (!text) return;
    inp.value = '';
    await fetch('/api/messages/send', {
      method: 'POST', headers: {'content-type': 'application/json'},
      body: JSON.stringify({key: currentKey, to_uid: activeFriend, text})
    });
    await loadMessages();
    await loadFriends();
  }
  $('chatSendBtn').addEventListener('click', sendChat);
  $('chatInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') sendChat(); });

  // восстанавливаем сохранённый ключ при загрузке страницы
  const savedKey = localStorage.getItem('vde_key');
  if (savedKey) {
    fetch('/api/me?key=' + encodeURIComponent(savedKey)).then((r) => r.json()).then((d) => {
      if (d.ok) {
        currentKey = savedKey; currentUid = d.uid; currentUser = d.username;
        $('keyText').textContent = savedKey;
        $('uidText').textContent = d.uid;
        $('keyResult').classList.remove('hidden');
        loadFriends();
      }
    }).catch(() => {});
  }

  fetch('/api/download-info').then((r) => r.json()).then((d) => {
    if (d.available && $('dlSize')) $('dlSize').textContent = '(' + d.size_mb + ' МБ)';
    if (d.new && d.new.available && $('verNewSize')) $('verNewSize').textContent = '(' + d.new.size_mb + ' МБ)';
    if (d.old && d.old.available && $('verOldSize')) $('verOldSize').textContent = '(' + d.old.size_mb + ' МБ)';
  }).catch(() => {});

  fetch('/stats').then((r) => r.json()).then((d) => {
    $('stUsers').textContent = d.registrations ?? '—';
    $('stMsgs').textContent = d.messages ?? '—';
    $('stImgs').textContent = d.images ?? '—';
  }).catch(() => {});
})();
