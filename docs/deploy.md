# Розгортання на Oracle Cloud Always Free

Застосунок переноситься цілком: ті самі контейнери Docker Compose і та сама база (≈ 6,9 ГБ),
плюс Caddy спереду — він сам отримує сертифікат HTTPS і вимагає вхід за паролем.
Ззовні відкриті лише порти 80 і 443; база й API доступні тільки всередині Docker.

Файли для сервера: `docker-compose.prod.yml`, `deploy/Caddyfile`, `deploy/dump_db.sh`,
`deploy/restore_db.sh`.

## 1. Акаунт і віртуальна машина

1. Зареєструватися на <https://www.oracle.com/cloud/free/> (потрібна банківська картка для
   перевірки; на Always Free гроші не знімаються). Домашній регіон обрати один раз —
   наприклад Frankfurt; змінити потім не можна.
2. **Compute → Instances → Create instance**:
   - Image: **Canonical Ubuntu 24.04** (aarch64);
   - Shape: **Ampere → VM.Standard.A1.Flex**, **4 OCPU, 24 GB RAM** (усе в межах Always Free);
   - Boot volume: **150 GB** (Always Free — до 200 GB разом);
   - Networking: створити VCN, **Assign a public IPv4 address**;
   - SSH keys: завантажити свій публічний ключ (`~/.ssh/id_ed25519.pub`; якщо немає —
     `ssh-keygen -t ed25519`).
   Якщо пише *Out of capacity* — спробувати інший availability domain або пізніше.
3. Записати **Public IP** машини.

## 2. Відкрити порти 80 і 443

1. **Networking → Virtual cloud networks → (ваша VCN) → Security Lists → Default** →
   *Add Ingress Rules*: Source `0.0.0.0/0`, TCP, Destination port `80`; і так само `443`.
2. На самій машині (образи Oracle Ubuntu мають власні правила iptables):

```bash
ssh ubuntu@<IP>
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

## 3. Адреса застосунку (безкоштовно)

Варіант 1 (рекомендовано) — **DuckDNS**: <https://www.duckdns.org>, вхід через GitHub чи Google,
створити піддомен, напр. `crypto-rag-pryima`, вписати Public IP → адреса
`crypto-rag-pryima.duckdns.org`.

Варіант 2 — без реєстрації, **sslip.io**: адреса `<IP з дефісами>.sslip.io`,
напр. для 129.146.12.34 → `129-146-12-34.sslip.io`.

## 4. Docker на сервері

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu
exit
```

(вийти й зайти знову по SSH, щоб група docker почала діяти)

## 5. Код і налаштування

```bash
git clone https://github.com/MarkiyanPryima/rag-crypto-market-analysis.git
cd rag-crypto-market-analysis
```

З ноутбука скопіювати `.env` (у ньому ключі — не показувати й не комітити):

```bash
scp ~/Desktop/master_work/rag-crypto-market-analysis/.env ubuntu@<IP>:~/rag-crypto-market-analysis/.env
```

На сервері в `.env`:
- змінити `DB_PASSWORD` на новий довгий пароль;
- додати три рядки (значення хешу — в **одинарних лапках**, бо в ньому є `$`):

```
APP_DOMAIN=crypto-rag-pryima.duckdns.org
BASIC_AUTH_USER=pryima
BASIC_AUTH_HASH='<хеш>'
```

Хеш пароля для входу:

```bash
docker run --rm caddy:2.10.2-alpine caddy hash-password --plaintext 'ваш-пароль'
```

## 6. Перенесення бази

На ноутбуці (≈ кілька хвилин; файл кілька ГБ):

```bash
cd ~/Desktop/master_work/rag-crypto-market-analysis && bash deploy/dump_db.sh
```

```bash
scp ~/Desktop/master_work/rag-crypto-market-analysis/deploy/crypto_rag.dump ubuntu@<IP>:~/rag-crypto-market-analysis/deploy/
```

На сервері — спершу лише база, потім відновлення:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d db
```

```bash
bash deploy/restore_db.sh
```

Наприкінці скрипт показує кількість статей, фрагментів, свічок і прогнозів — вони мають
збігатися з ноутбуком.

## 7. Запуск

Перша збірка на ARM — 10–20 хв:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
```

Відкрити `https://<APP_DOMAIN>` — браузер попросить логін і пароль з кроку 5.

## 8. Після запуску

- **Ліміт витрат OpenAI:** <https://platform.openai.com/settings/organization/limits> —
  виставити місячний ліміт (напр. $5), щоб помилка чи чужі запити не з'їли баланс.
- **Не запускати збирач двічі:** коли сервер працює, на ноутбуці зупинити застосунок,
  щоб дані не збиралися й не оброблялися в двох місцях:
  `docker compose stop collector forecaster` (або весь стек).
- **Оновлення коду:** на сервері `git pull` і та сама команда `up -d --build`.
- **Логи:** `docker compose -f docker-compose.yml -f docker-compose.prod.yml logs -f api`.
- **Резервна копія бази:** той самий `bash deploy/dump_db.sh` на сервері.
