// Slim in-game GVD HUD: Engage + settings + live wheel/pedal echo.
// Rich VISION lexicon stays on the OpenCV second screen (python/viz/stage.py).
// Data: gvdUi from gvd/main.lua (gvd_state.json + retail Direct Drive egoFb).
// app.json.directive must be camelCase "gvdApp" -- BeamNG UiAppsService looks up
// $injector.has(directive + 'Directive'), so kebab-case "gvd-app" never registers.
angular.module('beamng.apps')
.directive('gvdApp', [function () {
  return {
    templateUrl: '/ui/modules/apps/GVD/app.html',
    replace: true,
    restrict: 'EA',
    link: function (scope, element, attrs) {
      var POLICIES = ['modular', 'e2e', 'shadow'];

      var ui = {
        engaged: false, applying: false, link: 'none', hbAge: null, disengageReason: null,
        showPath: true, showGhosts: false, showScene: false,
        pythonBus: null, luaBus: null, product: null,
        policy: null, policyReq: null, e2eOk: null, vetoReason: null, e2eBackend: null,
        hz: null, camHz: null, ttc: null, aeb: null, n: null, speed: null,
        targetV: null, brakeCmd: null, steerDeg: null,
        pathConf: null, pathWidth: null, pathPreview: null, laneConf: null,
        camBackend: null, camNote: null, camOk: null, camTotal: null,
        vizWindow: null, vizScreen: null, vizNote: null, vizScreenReq: null,
        inferMs: null, rssMb: null, vramUsed: null, vramTotal: null, gpu: null,
        detector: null, actuator: null, cmdApplied: null, cmdReason: null,
        cmdSeq: null, cmdAckSeq: null, egoSource: null,
        clipTrigger: null, encodeBackend: null,
        steerInput: null, throttleInput: null, brakeInput: null,
        playerDevice: null, playerSteer: null, playerThrottle: null, playerBrake: null
      };
      var TELEMETRY = [
        'hz', 'camHz', 'ttc', 'aeb', 'n', 'speed', 'pathConf', 'pathWidth', 'pathPreview',
        'laneConf', 'policy', 'e2eOk', 'vetoReason', 'e2eBackend', 'camBackend', 'camNote',
        'targetV', 'brakeCmd', 'steerDeg', 'camOk', 'camTotal', 'vizWindow', 'vizScreen', 'vizNote',
        'inferMs', 'rssMb', 'vramUsed', 'vramTotal', 'gpu', 'detector', 'actuator',
        'cmdApplied', 'cmdReason', 'cmdSeq', 'cmdAckSeq', 'egoSource', 'clipTrigger',
        'encodeBackend', 'disengageReason', 'steerInput', 'throttleInput', 'brakeInput',
        'playerDevice', 'playerSteer', 'playerThrottle', 'playerBrake'
      ];

      scope.ui = ui;
      scope.policies = POLICIES;
      scope.nerd = false;

      var luaWarned = false;
      function lua(cmd) {
        try {
          if (typeof bngApi !== 'undefined' && bngApi.engineLua) {
            bngApi.engineLua(cmd);
            return true;
          }
        } catch (e) {
          if (!luaWarned) { luaWarned = true; try { console.warn('[GVD] engineLua failed', e); } catch (e2) {} }
          return false;
        }
        if (!luaWarned) { luaWarned = true; try { console.warn('[GVD] bngApi.engineLua unavailable'); } catch (e2) {} }
        return false;
      }
      function gvdLua(call) {
        return lua('if extensions and extensions.gvd_main then extensions.gvd_main.' + call + ' end');
      }

      scope.toggleEngage = function () { gvdLua('toggleEngage()'); };
      scope.setPath = function (v) { ui.showPath = !!v; gvdLua('setShowPath(' + (v ? 'true' : 'false') + ')'); };
      scope.setGhosts = function (v) { ui.showGhosts = !!v; gvdLua('setShowAgentGhosts(' + (v ? 'true' : 'false') + ')'); };
      scope.setPolicy = function (p) {
        if (POLICIES.indexOf(p) < 0) return;
        ui.policyReq = p;
        gvdLua("requestPolicy('" + p + "')");
      };
      // Open Supervisor: ask gvd_main to drop a launch request for the host watcher.
      // Client debounce ~2 s so double clicks write one request.
      scope.launchNote = '';
      var launchAt = 0;
      var launchTimer = null;
      scope.openSupervisor = function () {
        var now = Date.now();
        if (launchAt && (now - launchAt) < 2000) return;
        launchAt = now;
        var sent = gvdLua('requestOpenSupervisor()');
        scope.launchNote = sent ? 'Launching...' : 'Lua bridge unavailable';
        if (launchTimer) window.clearTimeout(launchTimer);
        launchTimer = window.setTimeout(function () {
          launchTimer = null;
          scope.$evalAsync(function () { scope.launchNote = ''; });
        }, 2000);
      };

      scope.setVizScreen = function (s) {
        s = String(s);
        if (['auto', '1', '2', '3'].indexOf(s) < 0) return;
        ui.vizScreenReq = s;
        gvdLua("requestVizScreen('" + s + "')");
      };

      function dash(v) { return (v === null || v === undefined || v === '') ? '--' : v; }
      function num1(v) {
        if (v === null || v === undefined || v === '') return '--';
        var n = Number(v);
        if (isNaN(n)) return '--';
        return n.toFixed(2);
      }
      scope.dash = dash;

      scope.linkLabel = function () {
        if (ui.link === 'live') return 'link live';
        if (ui.link === 'stale') return 'link stale';
        if (ui.link === 'mismatch') return 'link mismatch';
        return 'no link';
      };
      function holding() {
        if (!ui.engaged || ui.link === 'mismatch') return false;
        if (ui.link !== 'live') return true;
        var reason = String(ui.cmdReason || '');
        if (reason === 'preview_blocked' || reason === 'heartbeat_stale' || reason.indexOf('veto:') === 0 || reason.indexOf('scene_hold:') === 0) return true;
        if (ui.aeb === 'brake' || ui.aeb === 'warn') return true;
        if (ui.vetoReason === 'e2e_stub') return true;
        return false;
      }
      function driving() {
        if (ui.link !== 'live' || !ui.engaged || holding()) return false;
        if (ui.applying) return true;
        return ui.actuator === 'beamngpy' && ui.cmdApplied === true;
      }
      scope.driving = driving;
      scope.holding = holding;
      scope.rootClass = function () {
        return {
          'is-engaged': ui.engaged && ui.link === 'live' && !holding(),
          'is-drive': driving(),
          'is-hold': holding() || (ui.engaged && ui.link !== 'live' && ui.link !== 'mismatch'),
          'is-mismatch': ui.link === 'mismatch'
        };
      };
      scope.stateClass = function () {
        return {
          'is-on': ui.engaged && ui.link === 'live' && !driving() && !holding(),
          'is-drive': driving(),
          'is-hold': holding(),
          'is-mismatch': ui.link === 'mismatch'
        };
      };
      scope.stateLabel = function () {
        if (ui.link === 'mismatch') return 'MISMATCH';
        if (!ui.engaged) return 'DISENGAGED';
        if (holding()) return 'HOLD';
        return driving() ? 'DRIVE' : 'ENGAGED';
      };
      scope.stateReason = function () {
        if (ui.link === 'mismatch') return 'bus MISMATCH: python_bus and lua_bus differ - refuse';
        if (ui.engaged && ui.link === 'none') return 'dead-man: no telemetry, actuators off';
        if (ui.engaged && ui.link === 'stale') return 'dead-man: heartbeat stale, actuators off';
        if (ui.engaged) {
          if (ui.vetoReason === 'e2e_stub') return 'untrained e2e stub - hold';
          if (ui.aeb === 'brake') return 'AEB brake';
          if (ui.aeb === 'warn') return 'AEB warn';
          if (ui.cmdReason === 'preview_blocked') return 'preview hold - lane lines not seen';
          if (ui.vetoReason && ui.vetoReason !== 'none') return 'veto: ' + ui.vetoReason;
          if (driving()) return 'GVD holds the wheel - steer to take over';
          if (ui.actuator === 'cmd_json') return 'armed - waiting for supervisor commands';
          return 'armed - actuators idle';
        }
        var r = ui.disengageReason;
        if (r && r !== 'none' && r !== 'not_engaged') return 'last: ' + r;
        return 'standby';
      };

      scope.pathLine = function () {
        if (ui.link === 'mismatch') return 'refuse: not the same GVD folder';
        if (ui.link === 'none') return 'waiting for gvd_state.json';
        var low = ui.pathConf !== null && ui.pathConf < 0.45;
        var bits = ['conf ' + (ui.pathConf === null ? '--' : Number(ui.pathConf).toFixed(2)) + (low ? ' low' : '')];
        if (ui.pathWidth !== null && ui.pathWidth !== undefined) bits.push(Number(ui.pathWidth).toFixed(1) + ' m');
        if (ui.pathPreview) bits.push('preview path');
        if (ui.n !== null && ui.n !== undefined) bits.push(ui.n + ' tracked');
        return bits.join(' - ');
      };
      scope.segClass = function (p) {
        return { 'is-on': ui.policy === p, 'is-req': ui.policyReq === p && ui.policy !== p };
      };
      scope.policyLine = function () {
        if (ui.link === 'none') {
          return ui.policyReq ? ('requested ' + ui.policyReq + ' - supervisor not running') : 'supervisor not running';
        }
        var bits = [ui.e2eBackend === 'stub' ? 'e2e untrained stub' : ('e2e ' + dash(ui.e2eBackend))];
        bits.push('veto ' + dash(ui.vetoReason));
        if (ui.e2eOk === false) bits.push('e2e held by modular');
        if (ui.policyReq && ui.policyReq !== ui.policy) bits.push('requested ' + ui.policyReq + '...');
        return bits.join(' - ');
      };
      scope.camLine = function () {
        if (ui.link === 'none') return '--';
        var s = dash(ui.camBackend);
        if (ui.camTotal) s += ' - ' + ui.camOk + '/' + ui.camTotal + ' feeds';
        if (ui.camNote) s += ' - ' + ui.camNote;
        else if (ui.camBackend === 'window') s += ' - retail: cam_main only';
        return s;
      };
      scope.vizLine = function () {
        if (ui.link === 'none') return '--';
        if (!ui.vizWindow) return 'off - run python with --viz';
        return 'on - ' + dash(ui.vizNote || ('screen ' + dash(ui.vizScreen)));
      };
      scope.vizSel = function (s) {
        if (ui.vizScreenReq) return ui.vizScreenReq === s;
        return String(ui.vizScreen) === s;
      };
      scope.rateLine = function () {
        if (ui.link === 'none') return '--';
        return Math.round(ui.hz || 0) + ' Hz loop - ' + Math.round(ui.camHz || 0) + ' Hz cams - ' +
          (ui.inferMs === null ? '--' : Number(ui.inferMs).toFixed(1)) + ' ms infer';
      };
      scope.gpuLine = function () {
        if (ui.link === 'none') return '--';
        var vram = (ui.vramUsed === null ? '--' : Number(ui.vramUsed).toFixed(1)) + ' / ' +
          (ui.vramTotal === null ? '--' : Number(ui.vramTotal).toFixed(1)) + ' GB';
        return vram + (ui.gpu ? ' - ' + ui.gpu : '') + (ui.rssMb ? ' - rss ' + Math.round(ui.rssMb) + ' MB' : '');
      };
      scope.actuatorLine = function () {
        if (ui.link === 'none') return '--';
        var s = dash(ui.actuator);
        if (ui.applying) s += ' - mod driving';
        else if (ui.cmdApplied === false) s += ' - not applied';
        if (ui.cmdAckSeq != null && ui.cmdAckSeq >= 0) s += ' - ack ' + ui.cmdAckSeq + '/' + dash(ui.cmdSeq);
        if (ui.egoSource && ui.egoSource !== 'none') s += ' - ego ' + ui.egoSource;
        if (ui.cmdReason && ['ok', 'cmd_json_applied'].indexOf(ui.cmdReason) < 0) s += ' - ' + ui.cmdReason;
        return s;
      };
      scope.clipLine = function () {
        if (ui.link === 'none') return '--';
        return dash(ui.encodeBackend) + ' - last ' + dash(ui.clipTrigger);
      };
      scope.beatLine = function () {
        if (ui.link === 'mismatch') return 'MISMATCH - python_bus vs lua_bus';
        if (ui.link === 'none') return 'no gvd_state.json yet';
        var age = (ui.hbAge === null || ui.hbAge === undefined) ? '--' : Number(ui.hbAge).toFixed(2);
        return ui.link + ' - ' + age + ' s since last beat';
      };

      scope.busLine = function () {
        var prod = ui.product || '--';
        var luaB = (ui.luaBus === null || ui.luaBus === undefined || ui.luaBus === '') ? '--' : ui.luaBus;
        var py = (ui.pythonBus === null || ui.pythonBus === undefined || ui.pythonBus === '') ? '--' : ui.pythonBus;
        return prod + '  lua_bus=' + luaB + '  python_bus=' + py;
      };

      // Retail Direct Drive echo already on gvdUi: applied electrics + player lastInputs.
      scope.inputNote = function () {
        if (ui.steerInput === null && ui.playerSteer === null) return 'waiting for vehicle echo';
        return ui.playerDevice ? 'player device + applied electrics' : 'applied electrics (no player device)';
      };
      scope.axisPct = function (v, centered) {
        var n = Number(v);
        if (v === null || v === undefined || isNaN(n)) return 0;
        if (centered) return Math.max(0, Math.min(100, (n + 1) * 50));
        return Math.max(0, Math.min(100, n * 100));
      };
      scope.wheelMark = function (v) {
        return { left: scope.axisPct(v, true) + '%' };
      };
      scope.pedalFill = function (v) {
        return { width: scope.axisPct(v, false) + '%' };
      };
      scope.axisTxt = function (v) { return num1(v); };

      function ingest(data) {
        for (var k in data) {
          if (Object.prototype.hasOwnProperty.call(data, k)) ui[k] = data[k];
        }
        if (data.link === 'none') {
          for (var i = 0; i < TELEMETRY.length; i++) {
            var key = TELEMETRY[i];
            if (key === 'steerInput' || key === 'throttleInput' || key === 'brakeInput' ||
                key === 'playerDevice' || key === 'playerSteer' || key === 'playerThrottle' ||
                key === 'playerBrake') {
              continue;
            }
            ui[key] = null;
          }
        }
      }

      scope.$on('gvdUi', function (event, data) {
        if (!data) return;
        scope.$evalAsync(function () { ingest(data); });
      });
      scope.$on('gvdStrip', function (event, data) {
        if (!data || typeof data.engaged !== 'boolean') return;
        scope.$evalAsync(function () { ui.engaged = data.engaged; });
      });

      var tries = 0;
      var poke = window.setInterval(function () {
        tries++;
        if (tries > 10) { window.clearInterval(poke); poke = null; return; }
        lua('if extensions and extensions.gvd_main and extensions.gvd_main.pushUiState then extensions.gvd_main.pushUiState() end');
      }, 1000);

      scope.$on('$destroy', function () {
        if (poke) window.clearInterval(poke);
        if (launchTimer) window.clearTimeout(launchTimer);
      });
    }
  };
}]);
