; Inno Setup 6 script for distributing the standalone read-only ATIC Desktop GUI
; Build the PyInstaller bundle first via:
;   python scripts\package_atic_windows.py --mode pyinstaller --output-dir dist --version 0.2.0 --build-installer

#ifndef AppVersion
  #define AppVersion "0.2.0"
#endif

[Setup]
AppId={{8D6B4F6B-71D9-4A9E-9A2C-9F34C2B7E101}
AppName=MiBot ATIC
AppVersion={#AppVersion}
AppPublisher=MiBot Research
DefaultDirName={localappdata}\Programs\MiBot-ATIC
DefaultGroupName=MiBot ATIC
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=MiBot-ATIC-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\MiBot-ATIC.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Additional icons:"; Flags: unchecked

[Files]
Source: "..\dist\MiBot-ATIC\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\MiBot ATIC"; Filename: "{app}\MiBot-ATIC.exe"
Name: "{group}\ATIC User Guide"; Filename: "{app}\_internal\docs\ATIC_USER_GUIDE.md"
Name: "{group}\Uninstall MiBot ATIC"; Filename: "{uninstallexe}"
Name: "{userdesktop}\MiBot ATIC"; Filename: "{app}\MiBot-ATIC.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MiBot-ATIC.exe"; Description: "Launch MiBot ATIC (Read-Only Collector)"; Flags: nowait postinstall skipifsilent
