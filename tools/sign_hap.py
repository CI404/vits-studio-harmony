"""用 SDK 自带的 OpenHarmony 调试证书，为我们的 HAP 做本地签名。

不涉及 <OTHER_PROJECT> / MCU 工程的任何证书：
  - keystore: <DevEco SDK>/toolchains/lib/OpenHarmony.p12（SDK 自带，口令 123456）
  - 角色: "openharmony application release"（应用签名）+ "openharmony application profile debug"（profile 签名）

流程：
  1. 从 p12 导出应用证书链（leaf + CA + root）
  2. 用 UnsgnedDebugProfileTemplate.json 造 profile（换 bundle-name / device-id / 有效期）
  3. sign-profile -> profile.p7b
  4. sign-app    -> entry-default-signed.hap
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

SDK_LIB = Path(r"C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\lib")
JAVA = Path(r"C:\Program Files\Eclipse Adoptium\jre-17.0.16.8-hotspot\bin\java.exe")
KEYTOOL = Path(r"C:\Program Files\Eclipse Adoptium\jre-17.0.16.8-hotspot\bin\keytool.exe")
P12 = SDK_LIB / "OpenHarmony.p12"
PROFILE_CERT = SDK_LIB / "OpenHarmonyProfileDebug.pem"
SIGN_TOOL = SDK_LIB / "hap-sign-tool.jar"
TEMPLATE = SDK_LIB / "UnsgnedDebugProfileTemplate.json"

WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"<BUILD_DIR>\sign")
HAP_IN = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
    r"<BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-unsigned.hap")
BUNDLE = sys.argv[3] if len(sys.argv) > 3 else "com.vitsstudio.ondvice"
UDID = sys.argv[4] if len(sys.argv) > 4 else "51EE3727830991C861BD5E938B699E61783ED4C9472BF1C3EF8BF67B824A3D89"

STORE_PWD = "123456"
APP_ALIAS = "openharmony application release"
PROFILE_ALIAS = "openharmony application profile debug"


def run(cmd, capture=True):
    print(">", " ".join(str(c) for c in cmd[:6]), "...", flush=True)
    p = subprocess.run([str(c) for c in cmd], capture_output=capture, text=True)
    if p.returncode != 0:
        print(p.stdout[-1500:] if p.stdout else "", flush=True)
        print(p.stderr[-1500:] if p.stderr else "", flush=True)
        raise SystemExit(f"failed: {cmd[0]}")
    return p.stdout or ""


def export_cert(alias: str, out: Path) -> None:
    run([KEYTOOL, "-exportcert", "-rfc", "-alias", alias, "-keystore", P12,
         "-storepass", STORE_PWD, "-storetype", "PKCS12", "-file", out])


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)

    # 1) 证书链
    leaf, ca, root = WORK / "app_leaf.pem", WORK / "app_ca.pem", WORK / "app_root.pem"
    export_cert(APP_ALIAS, leaf)
    export_cert("openharmony application ca", ca)
    export_cert("openharmony application root ca", root)
    chain = WORK / "app_chain.pem"
    chain.write_text(leaf.read_text() + ca.read_text() + root.read_text(), encoding="utf-8")
    print("certs:", leaf.stat().st_size, ca.stat().st_size, root.stat().st_size, "->", chain.name)

    # 2) profile
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    now = int(time.time())
    tpl["uuid"] = f"vits-{int(time.time())}"
    tpl["validity"] = {"not-before": now - 86400, "not-after": now + 10 * 365 * 86400}
    tpl["bundle-info"]["bundle-name"] = BUNDLE
    tpl["bundle-info"]["development-certificate"] = leaf.read_text()
    tpl["bundle-info"]["distribution-certificate"] = leaf.read_text()
    tpl["debug-info"]["device-ids"] = [UDID]
    prof_json = WORK / "profile.json"
    prof_json.write_text(json.dumps(tpl, ensure_ascii=False, indent=2), encoding="utf-8")
    print("profile:", prof_json, "bundle:", BUNDLE)

    # 3) sign-profile
    prof_p7b = WORK / "profile.p7b"
    run([JAVA, "-jar", SIGN_TOOL, "sign-profile", "-mode", "localSign",
         "-keyAlias", PROFILE_ALIAS, "-keyPwd", STORE_PWD,
         "-keystoreFile", P12, "-keystorePwd", STORE_PWD,
         "-signAlg", "SHA256withECDSA", "-profileCertFile", PROFILE_CERT,
         "-inFile", prof_json, "-outFile", prof_p7b])
    print("profile signed:", prof_p7b.stat().st_size, "bytes")

    # 4) sign-app
    hap_out = WORK / "entry-default-signed.hap"
    run([JAVA, "-jar", SIGN_TOOL, "sign-app", "-mode", "localSign",
         "-keyAlias", APP_ALIAS, "-keyPwd", STORE_PWD,
         "-keystoreFile", P12, "-keystorePwd", STORE_PWD,
         "-signAlg", "SHA256withECDSA", "-appCertFile", chain,
         "-profileFile", prof_p7b, "-inFile", HAP_IN, "-outFile", hap_out])
    print("HAP signed:", hap_out, f"{hap_out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
