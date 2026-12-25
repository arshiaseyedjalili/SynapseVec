<div dir="rtl">

# راهنمای جامع فارسی کنترل ورودی‌ها، کنترل خروجی‌ها و استفاده عملی از SynapseVec

**[نسخه انگلیسی راهنما (`CONTROL_AND_USAGE_GUIDE.md`)](./CONTROL_AND_USAGE_GUIDE.md)** · **[مرجع CLI (`CLI_REFERENCE.md`)](./CLI_REFERENCE.md)** · **[مشخصات ریاضی (`MATHEMATICAL_SPECIFICATION.md`)](./MATHEMATICAL_SPECIFICATION.md)**

---

## فلسفه معماری: سیستم جعبه‌شیشه‌ای و قابل‌هدایت در زمان استنتاج

**SynapseVec** به جای یک رتبه‌بند جعبه‌سیاه غیرقابل‌تغییر، دو صفحه حاکمیتی متقارن و اعتبارسنجی‌شده (Schema-Validated) را در هر درخواست استنتاج در اختیار شما قرار می‌دهد:

1. **صفحه کنترل ورودی (`input_control`):** تعیین می‌کند **چه داده‌هایی و با چه وزنی** وارد انکودر فضای ۱۲ وجه ذهنی شوند، سیگنال‌های چندوجهی چطور ترکیب شوند، حافظه کوتاه‌مدت و بازخورد منفی با چه سرعتی زوال یابند، کاربران جدید (Cold-Start) چطور مقداردهی شوند و کدام کاندیداها قبل از امتیازدهی حذف یا مجاز شوند.
2. **صفحه کنترل خروجی (`output_control`):** تعیین می‌کند **خروجی نهایی** با کدام الگوریتم مرزی بهینه‌سازی شود (`pareto_hybrid`، `dpp`، `calibrated_kl` یا `mmr`)، موازنه دقیق بین دقت، تنوع هندسی، کالیبراسیون توزیعی، رفع سوگیری محبوبیت و کاوش بندیت آنلاین چقدر باشد، چه محدودیت‌های عدالتی (سقف نویسنده، سهم دم‌دراز) اعمال شود، سطح فایروال حریم خصوصی چه باشد و دقیقاً چه فیلدهایی در JSON پاسخ برگردانده شود.

هر درخواست کنترل‌شده علاوه بر نتایج رتبه‌بندی، دو شیء ممیزی شفاف برمی‌گرداند:
- **`control_audit`:** فهرست دقیق مقادیر اصلاح‌شده (Clamped Values)، محورهای هدایت‌شده و تعداد کاندیداهای فیلترشده پیش از رتبه‌بندی.
- **`pareto_metrics`:** اندازه‌گیری لحظه‌ای ۵ شاخص علمی روی همان خروجی (`calibration_kl_divergence`، `dpp_log_det_volume`، `intra_list_diversity_ild`، `exposure_gini` و `long_tail_share`).

---

## ۱. جدول کامل کنترل ورودی‌ها (`input_control`)

| فیلد | نوع و بازه مجاز | کاربرد و اثر دقیق در موتور |
| :--- | :--- | :--- |
| `dimension_weights` | نگاشت کلید محور به عدد در بازه `[0.0, 3.0]` | ضرایب هدایت لحظه‌ای هر یک از ۱۲ محور ذهنی روی بردار کاربر بدون نیاز به آموزش مجدد. مثال: `{ sleep_recovery: 1.9, physical_vitality: 0.4 }` فید را فوراً به سمت ریکاوری و آرامش هدایت می‌کند. |
| `signal_fusion.telemetry_weight` | عدد در `[0.0, 2.5]` | وزن سهم تله‌متری تجمعی رفتاری کاربر. با مقدار `0` تاریخچه عددی نادیده گرفته می‌شود. |
| `signal_fusion.posts_weight` | عدد در `[0.0, 2.5]` | وزن سهم معنایی پست‌های منتشرشده توسط خود کاربر. |
| `signal_fusion.activities_weight` | عدد در `[0.0, 2.5]` | وزن سهم فعالیت‌های تکمیل‌شده کاربر. |
| `signal_fusion.bio_weight` | عدد در `[0.0, 2.5]` | وزن سهم متن بیو و هویت پروفایل کاربر. |
| `signal_fusion.session_intent_weight` | عدد در `[0.0, 2.5]` | وزن نیت کوتاه‌مدت نشست فعلی (Session Intent). |
| `temporal_decay.session_half_life_min` | عدد در `[5, 1440]` دقیقه | نیمه‌عمر زوال نمایی رویدادهای مثبت اخیر در نشست جاری (پیش‌فرض: `45` دقیقه). |
| `temporal_decay.negative_feedback_half_life_days` | عدد در `[0.5, 90]` روز | نیمه‌عمر زوال نمایی بازخورد منفی نرم (`NOT_INTERESTED`، پیش‌فرض: `7` روز). |
| `candidate_filters.allowed_formats` | آرایه‌ای از `post \| reel \| task_log \| reflection \| audio` | فهرست مجاز فرمت‌های محتوا پیش از امتیازدهی. |
| `candidate_filters.excluded_formats` | آرایه‌ای از فرمت‌ها | حذف سخت فرمت‌های نامطلوب پیش از امتیازدهی. |
| `candidate_filters.required_tags` | `string[]` | الزام وجود حداقل یکی از تگ‌های مشخص‌شده در کاندیدا. |
| `candidate_filters.excluded_tags` | `string[]` | حذف سخت تمام محتواهایی که هر یک از این تگ‌ها را داشته باشند. |
| `candidate_filters.excluded_author_ids` | `string[]` | حذف سخت تولیدکنندگان مشخص‌شده پیش از رتبه‌بندی. |
| `candidate_filters.max_age_days` | عدد یا `null` | حذف پست‌های قدیمی‌تر از $N$ روز. |
| `candidate_filters.min_engagement` | عدد در `[0, 100000]` | حداقل آستانه تعامل کل (`likes + comments + gifts`). |
| `candidate_filters.exclude_already_followed` | `boolean` | کنترل حذف یا نمایش افراد دنبال‌شده در پیشنهاد افراد. |
| `cold_start_mode` | `deterministic_fnv1a \| uniform_prior \| strict_zero` | تعیین نحوه مقداردهی اولیه بردار کاربران جدید و کم‌داده. |

---

## ۲. جدول کامل کنترل خروجی‌ها (`output_control`)

| فیلد | نوع و بازه مجاز | کاربرد و اثر علمی در خروجی |
| :--- | :--- | :--- |
| `rerank_strategy` | `pareto_hybrid \| dpp \| calibrated_kl \| mmr` | انتخاب زنده حل‌کننده بهینه‌سازی خروجی به ازای هر درخواست. |
| `objectives.relevance_lambda` | عدد در `[0.2, 0.98]` | موازنه دقت در برابر تکرار معنایی در `mmr` و `pareto_hybrid`. |
| `objectives.dpp_quality_beta` | عدد در `[0.5, 6.0]` | دمای کیفیت $\beta$ در کرنل DPP به شکل $L_{ij} = \exp(\beta r_i)\phi_i^\top\phi_j\exp(\beta r_j)$. مقدار کمتر ← تنوع هندسی بیشتر؛ مقدار بیشتر ← تمرکز شدیدتر روی دقت. |
| `objectives.calibration_gamma` | عدد در `[0.0, 0.85]` | ضریب جریمه واگرایی Steck KL ($\gamma$). مقدار بالاتر، تناسب ۱۲بُعدی خروجی را بسیار نزدیک به توزیع واقعی کاربر نگه می‌دارد. |
| `objectives.popularity_debias_eta` | عدد در `[0.0, 1.0]` | توان وزن‌دهی عکس احتمال خلاف‌واقع (IPS). مقدار `0.0` بدون اصلاح محبوبیت و مقادیر `0.7–1.0` تقویت جدی محتوای دم‌دراز. |
| `objectives.bandit_exploration_alpha` | عدد در `[0.0, 1.5]` | ضریب کاوش معرفتی در بندیت ۱۲بُعدی LinUCB ($\alpha\sqrt{x^\top A^{-1}x}$) برای کشف علایق تازه و شکستن یکنواختی. |
| `objectives.wellbeing_multiplier` | عدد در `[0.0, 2.0]` | ضریب تقویت محتوای سازنده، آرامش‌بخش و ارتقادهنده سلامت روان. |
| `objectives.freshness_multiplier` | عدد در `[0.0, 2.0]` | ضریب تقویت تازگی زمانی محتوا. |
| `constraints.limit` | عدد صحیح در `[1, 200]` | حداکثر تعداد آیتم در خروجی نهایی. |
| `constraints.min_score_threshold` | عدد در `[0.0, 0.95]` | کف حداقل امتیاز؛ کاندیداهای ضعیف‌تر حذف می‌شوند. |
| `constraints.max_items_per_author` | عدد صحیح در `[1, 50]` | سقف سخت تعداد آیتم از یک تولیدکننده برای پایین نگه‌داشتن شاخص Exposure Gini. |
| `constraints.min_long_tail_share` | عدد در `[0.0, 0.6]` | تضمین کف درصدی سهم تولیدکنندگان دم‌دراز (کمتر دیده‌شده) در فهرست نهایی. |
| `constraints.creator_fatigue_penalty` | عدد در `[0.0, 0.35]` | جریمه تدریجی تکرار یک نویسنده در لیست خروجی. |
| `constraints.exploration_split` | `{ core, related, exploration }` | نسبت تقسیم لایه‌های خروجی (پیش‌فرض: `70%` هسته، `20%` مرتبط، `10%` کاوش). |
| `privacy_mode` | `strict_firewall \| anonymize_all` | در `strict_firewall` پروفایل‌های خصوصی بدون هیچ نشت PII ماسک می‌شوند؛ در `anonymize_all` کل افراد خروجی ناشناس می‌شوند. |
| `response_contract` | `{ include_vectors, include_score_breakdown, include_explanations, include_pareto_metrics, include_control_audit }` | کنترل دقیق حجم بسته خروجی (سبک برای موبایل یا کامل با تمام جزئیات تحلیلی برای پژوهش و دیباگ). |

---

## ۳. پنج پریست علمی آماده (`preset_id`)

می‌توانید صرفاً با ارسال `preset_id` هر دو صفحه ورودی و خروجی را هم‌زمان پیکربندی کنید و در صورت نیاز هر فیلد دلخواه را روی آن بازنویسی (Override) کنید:

1. **`pareto_research_default`** — تعادل مرزی بین دقت ۱۲بُعدی، تنوع، کالیبراسیون Steck KL ($\gamma = 0.28$)، رفع سوگیری IPS ($\eta = 0.35$) و کاوش LinUCB ($\alpha = 0.22$).
2. **`dpp_maximum_diversity`** — اجرای خالص Fast Greedy MAP DPP با کاوش $\alpha = 0.45$، سقف `1` آیتم به ازای هر نویسنده و کف `35%` برای محتوای دم‌دراز (مناسب شکستن کامل اتاق پژواک).
3. **`steck_strict_calibration`** — کمینه‌سازی شدید واگرایی KL ($\gamma = 0.62$) برای حفظ نسبت دقیق علایق ۱۲بُعدی کاربر.
4. **`counterfactual_fairness`** — رفع سوگیری شدید محبوبیت ($\eta = 0.80$)، سقف `1` آیتم به ازای هر نویسنده و کف `45%` دم‌دراز برای نزدیک‌کردن شاخص جینی به صفر.
5. **`recovery_and_wellbeing`** — هدایت هم‌زمان محورهای ورودی (`sleep_recovery × 1.85`، `mindfulness_calm × 1.65`، `stress_resilience × 1.60`) و تقویت ضریب خروجی `wellbeing_multiplier = 1.85`.

---

## ۴. راهنمای عملی استفاده از REST API و CLI

### الف) فراخوانی کامل از طریق REST API (`POST /v1/recommend/controlled`)

```bash
curl -X POST http://localhost:4012/v1/recommend/controlled \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "usr_elena",
    "target": "all",
    "input_control": {
      "dimension_weights": { "sleep_recovery": 1.8, "mindfulness_calm": 1.6 },
      "candidate_filters": { "allowed_formats": ["reflection", "audio", "task_log"], "max_age_days": 14 }
    },
    "output_control": {
      "rerank_strategy": "dpp",
      "objectives": {
        "dpp_quality_beta": 2.0,
        "calibration_gamma": 0.35,
        "popularity_debias_eta": 0.65,
        "bandit_exploration_alpha": 0.30
      },
      "constraints": { "limit": 5, "max_items_per_author": 1, "min_long_tail_share": 0.4 },
      "privacy_mode": "strict_firewall",
      "response_contract": { "include_vectors": false, "include_pareto_metrics": true, "include_control_audit": true }
    }
  }'
```

### ب) تغییر زنده سیاست پیش‌فرض سراسری سرویس (`PUT /v1/control/policy`)

```bash
curl -X PUT http://localhost:4012/v1/control/policy \
  -H "Content-Type: application/json" \
  -d '{
    "preset_id": "counterfactual_fairness",
    "output_control": { "constraints": { "max_items_per_author": 1 } }
  }'
```

### پ) ثبت پاداش آنلاین برای بندیت ۱۲بُعدی LinUCB (`POST /v1/bandit/feedback`)

```bash
curl -X POST http://localhost:4012/v1/bandit/feedback \
  -H "Content-Type: application/json" \
  -d '{ "entity_type": "post", "entity_id": "post_101", "reward": 1.0 }'
```

### ت) اجرای همان سیاست‌ها مستقیماً با CLI تخصصی `synapsevec`

```bash
# لیست تمام پریست‌های علمی
npm run cli -- presets

# اجرای کنترل کامل ورودی و خروجی از فایل JSON + بازنویسی زنده تعداد نتایج
npm run cli -- recommend --user usr_elena --policy-file ./my-policy.json --k 4 --json

# کنترل مستقیم تمام پرچم‌ها بدون فایل
npm run cli -- recommend --user usr_elena --strategy calibrated_kl --steer intellectual_focus=1.9,tech_innovation=1.5 --gamma 0.55 --eta 0.5 --max-author 1 --k 5

# نمایش ماتریس شباهت کسینوسی N×N بین کاربران، پست‌ها و فعالیت‌ها
npm run cli -- matrix

# اجرای بنچمارک کامل ۴ استراتژی پارتو در فرمت JSON برای تست‌های CI
npm run cli -- benchmark --json
```

</div>
