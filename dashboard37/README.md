# RoadGuard AI · Yol baxışları

Team 22 · Windows üçün panel əlavəsi · Addım 37

Telefonun artıq göndərdiyi JPEG kadrını noutbukda seçilmiş model bir dəfə emal edir. Modelin həddi keçən çərçivələri varsa, server müşahidəni saxlayır. Panel açıq olmasa belə, server işləyərkən qeydlər toplanır. Açıq panel hər 800 millisaniyədən bir yeni qeyd olub-olmadığını yoxlayır. Şəbəkə və emal müddəti ümumi gecikməyə təsir edir.

## Noutbukda işə salmaq

Mövcud 64 bit Windows, Python 3.12, RoadGuard_Windows_23 qovluğu və təsdiqlənmiş RTX 4050 mühiti lazımdır. Bu əlavə quraşdırma və təlim başlatmır. Əvvəlki Windows paketini, təsdiq fayllarını və modelləri olduğu kimi saxlayın. Əvvəlki RoadGuard RTX serveri 8723 portunu tutursa, yalnız həmin serverin terminalında Ctrl+C basın. İşləyən Tailscale pəncərəsini saxlayın.

Hazır paketi istifadə edirsinizsə, RoadGuard_Panel37.pyz faylını Downloads qovluğuna yerləşdirin. Mənbədən işləyirsinizsə, əvvəlcə reponun kökündə paketi yığın.

```powershell
py -3.12 -B .\dashboard37\build.py "$HOME\Downloads\RoadGuard_Panel37.pyz"
```

Birinci PowerShell pəncərəsində bu əmri icra edin.

```powershell
py -3.12 -I -B "$HOME\Downloads\RoadGuard_Panel37.pyz" --start
```

PANEL READY görünəndə brauzerdə panel açılır. Açılmasa, noutbukda [panelə keçin](http://127.0.0.1:8723/dashboard) və həmin terminaldakı DASHBOARD CODE kodunu daxil edin. Serveri yenidən açanda hər iki kod dəyişir. Terminal görüntüsünü paylaşmayın.

Tailscale Serve artıq işləyirsə onu olduğu kimi saxlayın. Əks halda ikinci PowerShell pəncərəsində əvvəl istifadə etdiyiniz əmri icra edin.

```powershell
tailscale serve 8723
```

Noutbuk və telefon əvvəlki şəxsi Tailscale şəbəkəsinə qoşulu olmalıdır. Noutbuku oyaq, iki terminalı açıq saxlayın. Telefonda Safari ilə Tailscale-in verdiyi HTTPS ünvanını açın. Ünvanın sonuna /dashboard əlavə etməyin. Əvvəldən açıq səhifəni yeniləyin və PHONE CODE kodunu daxil edin. Noutbukda iki serveri eyni portda açmayın.

## Bir dəqiqəlik qəbul sınağı

1. Telefonda “Panelə avtomatik göndər” aktiv qalsın. Model menyusundan Quito YOLOv8s seçin. Confidence üçün Reset düyməsindən istifadə edin.
2. “Check a validation image” düyməsini basın. Czech_001278 kadrında D40 üçün təxminən 47% inam balı gözlənilir. Bu rəqəm bir çərçivəyə aiddir.
3. Telefonda “Paneldə saxlanıldı” və qeyd nömrəsi görünür. Paneldə “Hamısı” və ya “Sınaq” bölməsində eyni nömrəni və şəkli yoxlayın. Sınaqlar yol statistikası və hesabatlara daxil edilmir.
4. Komandanın modelini yoxlamaq üçün RoadGuard YOLO11s seçin. “Start Live Detection” düyməsini basın və kameraya icazə verin. İstəsəniz “Upload photo” ilə yeni şəkil seçin. Zədə həddi keçibsə, müşahidə “Baxışda” statusu ilə gəlir. Kamera qarşısında zədə görünmədikdə qeyd yaranmaması normaldır.
5. Şəkli böyüdün, çərçivəni yoxlayın, “Təsdiqlə” və ya “Yanlış siqnal” seçin. “Canlıya qayıt” düyməsi avtomatik olaraq ən yeni müşahidəni seçir. Tarixçə və hesabatı yoxlayın. Sınaqdan sonra “Stop Live Detection” düyməsini basın.

## İstifadə və məxfilik

- Panel D00 uzununa çat, D10 eninə çat, D20 torvari çat və D40 çuxur siniflərini göstərir. Foto seçildiyi və ya canlı kadr göndərildiyi an aktiv hədd tətbiq edilir. Sonradan həddi dəyişmək əvvəlki qeydi dəyişmir. Eyni şəkil üzərində “Compare models” əməliyyatı əlavə qeyd yaratmır.
- Bir müşahidə bir kadrdır. Bir kadrda bir neçə çərçivə ola bilər. Eyni kamera sessiyasında və modeldə yaxın vaxtlı, eyni sinifli və üst-üstə düşən çərçivələr birləşdirilir. Kamera hərəkət edəndə, zədə yenidən görünəndə və ya ilk GPS ölçməsi gələndə yenidən qeyd oluna bilər. Müşahidələrin sayı unikal zədə sayı kimi təqdim edilməməlidir.
- “Panelə avtomatik göndər” ilkin olaraq açıqdır. Söndürüləndə sonrakı kadrlar noutbukda emal edilir, panel arxivinə yazılmır. Əvvəlki qeydlər saxlanır. Şəbəkə kəsiləndə göndərilməmiş kadrlar üçün oflayn növbə yoxdur.
- “Canlı baxışda GPS-i panelə göndər” ayrı icazədir və ilkin olaraq bağlıdır. 15 saniyədən köhnə ölçmələr, yüklənmiş fotolar və sınaq kadrları üçün GPS əlavə edilmir. Koordinat telefonun yerini göstərir. GPS-i aktiv edəndən sonra ölçməni gözləyin. “Attach GPS to JSON” telefonda saxlanan fayla aiddir.
- “Xəritəni göstər” seçiləndə həmin koordinatlar OpenStreetMap xidmətinə ötürülür. Xəritə üçün internet lazımdır. İcazə və ya düzgün ölçmə olmadıqda xəritədə süni nöqtə göstərilmir.
- “Hesabat” seçilmiş tarix, sinif və status üzrə xülasə verir. Çap / PDF xülasə üçündür. CSV hər kadr üçün bir sətir, JSON isə çərçivələr, bal, model və digər detalları verir. Koordinatları ixraca ayrıca əlavə etmək lazımdır. Şəkilləri “Şəkli yüklə” ilə ayrıca saxlayın.
- Şəkillər, vaxt, nəticə və icazə verilmiş məkan noutbukda `%LOCALAPPDATA%\RoadGuardAI\panel37\observations.sqlite3` faylında saxlanır. Fayl əlavə şifrələnmir. Onu, giriş kodlarını, şəkilləri və GPS qeydlərini GitHub-a yükləməyin. Giriş kodlarını yalnız etibar etdiyiniz şəxslərlə paylaşın. Açıq internet üçün nəzərdə tutulmayıb.
- Hədd 2 500 qeyd və ya 512 MiB şəkil və miniatür məlumatıdır. Bazanın diskdə tutduğu yer bir qədər artıq ola bilər. Həddə çatdıqda yeni qeyd saxlanmır. Köhnə qeydlər avtomatik silinmir. Lazım olmayan qeydi yoxladıqdan sonra zibil qutusu düyməsi ilə silə bilərsiniz.
- İş bitdikdə telefon kamerasını bağlayın. Açdığınız iki terminalda Ctrl+C basın. Növbəti açılışda tarixçə qalır. Əvvəlki versiyaya qayıtmaq üçün paneli dayandırıb əvvəlki roadguard_rtx.py faylını --start ilə işə salın.

## Mənbə kodu və sınaqlar

Əlavə Windows 23 müştərisinin təsdiqlənmiş versiyasını açılış zamanı müvəqqəti qovluqda genişləndirir. Yığma skripti reponun kökündəki [roadguard_rtx.py](../roadguard_rtx.py) faylının SHA-256 dəyərini yoxlayır və onu paketə daxil edir. Paketə çəkilər, real müşahidələr, qoşulma kodları və ya önbaxış şəkilləri daxil edilmir.

dashboard37 qovluğunda Python 3.12 ilə sınaqları və paketləməni icra etmək olar. İkinci sınaq üçün Node.js 18 və ya daha yeni versiya kifayətdir. Canlı tətbiq Node.js tələb etmir.

```powershell
py -3.12 -B -m unittest discover -s tests -v
node tests/test_sync.js
py -3.12 -B build.py
```

build.py mövcud faylın üzərinə yazmır. Başqa çıxış faylı seçmək üçün ilk arqument kimi yeni yol göstərin. Quraşdırılmış noutbukda --check seçimi serveri açmadan faylları və portu yoxlayır. --no-browser seçimi brauzerin avtomatik açılmasını dayandırır. Windows paketi fərqli qovluqdadırsa, --root ilə həmin qovluğu göstərin.
