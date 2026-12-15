[Setup]
AppId=wiseakk.AeroVision
AppName=AeroVision
AppVersion=0.8.0
DefaultDirName={localappdata}\Programs\AeroVision
DefaultGroupName=AeroVision
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableDirPage=no
OutputDir=..\..\dist
OutputBaseFilename=AeroVision-0.8-Windows-x64-Setup
Compression=lzma2/fast
SolidCompression=yes
UninstallDisplayIcon={app}\AeroVision.exe
[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked
[Files]
Source: "..\..\dist\AeroVision\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{group}\AeroVision"; Filename: "{app}\AeroVision.exe"
Name: "{autodesktop}\AeroVision"; Filename: "{app}\AeroVision.exe"; Tasks: desktopicon
