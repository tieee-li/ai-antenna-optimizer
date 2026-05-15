@echo off
echo === Generating SSH key for GitHub push ===
"C:\Program Files\Git\usr\bin\ssh-keygen.exe" -t ed25519 -f "C:\sshkeys\id_ed25519" -N "" 2>nul
if %ERRORLEVEL% EQU 0 (
    echo [OK] SSH key generated at C:\sshkeys\id_ed25519.pub
) else (
    echo [WARN] Key may already exist, continuing...
)
