/**
 * git-operations.js - Git 初始化、提交与推送
 * 
 * 使用 Node.js child_process 执行 Git 命令，
 * 避免中文用户名路径下的编码问题。
 */

const { execSync } = require("child_process");
const fs = require("fs");
const path = require("path");

const GIT_EXE = "C:/Program Files/Git/cmd/git.exe";
const PROJ_DIR = "C:\\Users\\hp\\Projects\\ai-antenna-optimizer";
const GITHUB_USER = "tieee-li";
const REPO_NAME = "ai-antenna-optimizer";

function runGit(args, options = {}) {
    const cmd = `"${GIT_EXE}" ${args}`;
    console.log(`[git] ${args}`);
    try {
        const result = execSync(cmd, {
            encoding: "utf-8",
            cwd: PROJ_DIR,
            stdio: options.silent ? "pipe" : "inherit",
            timeout: 60000,
            ...options,
        });
        return result ? result.trim() : "";
    } catch (e) {
        console.error(`[git error] ${e.message}`);
        throw e;
    }
}

function main() {
    console.log("=== AI Antenna Optimizer - Git 操作 ===\n");

    // Step 1: Init
    try { runGit("init"); } catch(e) {}
    
    // Step 2: Config user
    runGit(`config user.name "tieee-li"`);
    runGit(`config user.email "${GITHUB_USER}@users.noreply.github.com"`);

    // Step 3: Branch name
    runGit('branch -M main');

    // Step 4: Add all files
    runGit("add .");

    // Step 5: Check status
    const status = runGit("status --short", { silent: true });
    console.log("\n--- Staged files ---");
    console.log(status);
    const lineCount = status.split("\n").filter(l => l.trim()).length;
    console.log(`\nTotal: ${lineCount} files staged\n`);

    // Step 6: Commit with message file
    const msgFile = path.join(PROJ_DIR, "__commit_msg.txt");
    const commitMsg = `feat: AI Antenna Optimizer - AI驱动天线参数自动优化框架

核心功能:
- PSO/GA/Bayesian 三种优化引擎，支持多算法切换
- 天线参数编解码器 (连续空间 ↔ 物理参数)
- HFSS COM 自动化接口 + 代理模型双后端
- 多目标适应度评估 (增益/S11/效率/尺寸)
- 完整 CLI 入口 + 收敛可视化

目标痛点: 小型化天线增益不足 + 人工调参效率低
应用方向: 900MHz 平面微带八木天线参数寻优`;
    fs.writeFileSync(msgFile, commitMsg, "utf-8");
    runGit(`commit -F "${msgFile}"`);
    fs.unlinkSync(msgFile);

    console.log("\n✅ 本地仓库初始化完成!\n");
    console.log(`下一步: 手动创建远程仓库并推送:`);
    console.log(`  1. 打开 https://github.com/new`);
    console.log(`  2. Repository name: ${REPO_NAME}`);
    console.log(`  3. 选择 Private（或 Public）`);
    console.log(`  4. 不要勾选 README/.gitignore/license`);
    console.log(`  5. 点击 Create repository`);
    console.log(`  6. 运行以下命令推送:`);
    console.log(`     git remote add origin git@github.com:${GITHUB_USER}/${REPO_NAME}.git`);
    console.log(`     git push -u origin main`);

}

main();
